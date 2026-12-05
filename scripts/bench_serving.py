"""Benchmark Cosmos 3 serving engines on identical requests: vLLM-Omni, SGLang Diffusion, NIM, Diffusers.

    python scripts/bench_serving.py --engine vllm --task i2v --container bench-vllm
    python scripts/bench_serving.py --engine sglang --task policy --container bench-sglang --url http://127.0.0.1:30000
    python scripts/bench_serving.py --engine diffusers --task i2v      # in-process baseline, no server

Tasks (the same settings go to every engine):
  i2v     Cosmos3-Edge image-to-video with generate.py's defaults: 832x480, 121 frames, 20 steps,
          guidance 6.0, flow shift 12, seed 0, NVIDIA's example image and JSON prompts.
  policy  Cosmos3-Edge-Policy-DROID: one 640x540 DROID observation -> a [32, 8] action chunk,
          4 steps, guidance 3.0, flow shift 5.0, 15 Hz (the model card's real-time PyTorch setting,
          which is also NIM's edge-droid default).

For a server engine it waits until the server is ready, records startup time from the container's
start, sends one warmup request and then --runs timed ones. GPU memory is sampled from nvidia-smi for
the whole card, so `gpu_idle_mib` (taken before any request) is what other processes held. Host
memory is the container cgroup's peak anonymous memory (page cache excluded).
Results append to outputs/bench/results.jsonl.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "outputs" / "bench"
DEFAULT_URL = {"vllm": "http://127.0.0.1:8000", "sglang": "http://127.0.0.1:30000", "nim": "http://127.0.0.1:8000"}
HEALTH = {"vllm": ["/health"], "sglang": ["/health", "/v1/models"], "nim": ["/v1/health/ready"]}

I2V = {"width": 832, "height": 480, "frames": 121, "fps": 24, "steps": 20, "guidance": 6.0, "shift": 12.0,
       "seed": 0}
POLICY = {"chunk": 32, "steps": 4, "guidance": 3.0, "shift": 5.0, "fps": 15, "seed": 0,
          "prompt": "Pick up the object and place it in the target container."}
MODEL = {"i2v": "nvidia/Cosmos3-Edge", "policy": "nvidia/Cosmos3-Edge-Policy-DROID"}


# ---------------------------------------------------------------- inputs

def i2v_inputs() -> dict:
    from common import asset

    image = asset("edge", "assets/example_i2v_input.jpg").read_bytes()
    prompt = json.dumps(json.loads(asset("edge", "assets/example_i2v_prompt.json").read_text()))
    negative = json.dumps(json.loads(asset("edge", "assets/negative_prompt.json").read_text()))
    return {"image": image, "prompt": prompt, "negative": negative}


def policy_inputs() -> dict:
    from diffusers.utils import load_video
    from policy import CAMERAS, EPISODE, concat_view

    if not EPISODE.exists():
        raise SystemExit("Run `make framework` first: the DROID observation comes from cosmos-framework.")
    frames = {name: load_video(str(EPISODE / folder / "chunk-000" / "file-000.mp4"))[0]
              for name, folder in CAMERAS.items()}
    observation = concat_view(frames)  # 640x540: wrist on top, two exterior views below
    buf = io.BytesIO()
    observation.save(buf, format="PNG")
    return {"image": buf.getvalue(), "pil": observation, "prompt": POLICY["prompt"]}


# ---------------------------------------------------------------- monitors

class Sampler:
    """Peak whole-card GPU memory and utilisation, and peak container anonymous memory."""

    def __init__(self, container: str | None):
        self.cgroup = None
        if container:
            cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", container],
                                 capture_output=True, text=True, check=False).stdout.strip()
            path = Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.stat")
            self.cgroup = path if path.exists() else None
        self.gpu_mib = self.gpu_util = self.anon_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False).stdout
        mem, util = (int(x) for x in out.split("\n")[0].split(","))
        self.gpu_mib, self.gpu_util = max(self.gpu_mib, mem), max(self.gpu_util, util)
        if self.cgroup:
            for line in self.cgroup.read_text().splitlines():
                if line.startswith("anon "):
                    self.anon_bytes = max(self.anon_bytes, int(line.split()[1]))
                    break

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(0.2)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False).stdout
    return int(out.split("\n")[0])


def wait_ready(engine: str, url: str, container: str | None, timeout: float) -> float | None:
    """Poll the health endpoint; return seconds from container start to ready (None if unknown)."""
    deadline = time.monotonic() + timeout
    while True:
        for path in HEALTH[engine]:
            try:
                if requests.get(url + path, timeout=5).status_code == 200:
                    ready = datetime.now(UTC)
                    if not container:
                        return None
                    started = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}", container],
                                             capture_output=True, text=True, check=False).stdout.strip()
                    started = datetime.fromisoformat(started[:26].rstrip("Z")).replace(tzinfo=UTC)
                    return (ready - started).total_seconds()
            except requests.RequestException:
                pass
        if container:
            state = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}}", container],
                                   capture_output=True, text=True, check=False).stdout.strip()
            if state != "running":
                raise SystemExit(f"container {container} is {state or 'gone'}; see `docker logs {container}`")
        if time.monotonic() > deadline:
            raise SystemExit(f"{engine} not ready after {timeout:.0f} s")
        time.sleep(5)


# ---------------------------------------------------------------- requests

def poll_job(session: requests.Session, url: str, job_id: str) -> dict:
    while True:
        job = session.get(f"{url}/v1/videos/{job_id}", timeout=60).json()
        status = job.get("status")
        if status in ("completed", "succeeded"):
            return job
        if status in ("failed", "cancelled", "error"):
            raise RuntimeError(f"job {job_id} {status}: {json.dumps(job)[:500]}")
        time.sleep(0.05)


def video_form(inp: dict, extra: dict) -> tuple[dict, dict]:
    data = {
        "model": MODEL["i2v"], "prompt": inp["prompt"], "negative_prompt": inp["negative"],
        "size": f"{I2V['width']}x{I2V['height']}", "num_frames": str(I2V["frames"]), "fps": str(I2V["fps"]),
        "num_inference_steps": str(I2V["steps"]), "guidance_scale": str(I2V["guidance"]),
        "flow_shift": str(I2V["shift"]), "seed": str(I2V["seed"]),
        "extra_params": json.dumps({"use_resolution_template": False, "use_duration_template": False,
                                    "guardrails": False, **extra}),
    }
    files = {"input_reference": ("input.jpg", inp["image"], "image/jpeg")}
    return data, files


def request_i2v(engine: str, session: requests.Session, url: str, inp: dict, extra: dict) -> bytes:
    data, files = video_form(inp, extra)
    if engine == "vllm":
        r = session.post(f"{url}/v1/videos/sync", data=data, files=files,
                         headers={"Accept": "video/mp4"}, timeout=3600)
        r.raise_for_status()
        return r.content
    if engine == "sglang":
        r = session.post(f"{url}/v1/videos", data=data, files=files, timeout=60)
        r.raise_for_status()
        job = poll_job(session, url, r.json()["id"])
        return session.get(f"{url}/v1/videos/{job['id']}/content", timeout=600).content
    raise SystemExit(f"{engine} has no Cosmos3-Edge image-to-video (NIM serves only the Edge DROID policy)")


def request_policy(engine: str, session: requests.Session, url: str, inp: dict, extra: dict) -> dict:
    b64 = base64.b64encode(inp["image"]).decode()
    p = POLICY
    if engine == "nim":
        body = {"model_mode": "policy", "prompt": inp["prompt"], "input_reference": f"data:image/png;base64,{b64}",
                "num_inference_steps": p["steps"], "guidance_scale": p["guidance"], "flow_shift": p["shift"],
                "seed": p["seed"],
                "action_params": {"domain_name": "droid_lerobot", "action_chunk_size": p["chunk"],
                                  "observation": {"observation/joint_position": [0.0] * 7,
                                                  "observation/gripper_position": 0.0}}, **extra}
        r = session.post(f"{url}/v1/infer", json=body, timeout=600)
        r.raise_for_status()
        return r.json()["action"]
    if engine == "sglang":
        body = {"input": {"task": inp["prompt"], "observation": {"image": {"b64_json": b64}}},
                "parameters": {"action_mode": "policy", "action_horizon": p["chunk"], "domain_name": "droid_lerobot",
                               "height": 540, "width": 640, "fps": p["fps"], "num_inference_steps": p["steps"],
                               "guidance_scale": p["guidance"], "flow_shift": p["shift"], "seed": p["seed"], **extra}}
        r = session.post(f"{url}/v1/actions/generations", json=body, timeout=600)
        r.raise_for_status()
        return r.json()["data"][0]["action"]
    if engine == "vllm":
        # vLLM-Omni serves DROID policies only over OpenPI's realtime WebSocket (one obs -> one chunk).
        global _OPENPI
        if _OPENPI is None:
            _OPENPI = OpenPIClient(url)
        return _OPENPI.infer(inp, extra).tolist()
    raise SystemExit(f"unknown engine {engine}")


_OPENPI = None


class OpenPIClient:
    """Minimal OpenPI client: msgpack frames with msgpack-numpy array markers over a WebSocket."""

    def __init__(self, url: str):
        from websockets.sync.client import connect

        self.ws = connect(url.replace("http", "ws", 1) + "/v1/realtime/robot/openpi",
                          max_size=None, open_timeout=60, compression=None)
        self.metadata = self._unpack(self.ws.recv())

    @staticmethod
    def _pack(obj) -> bytes:
        import msgpack
        import numpy as np

        def default(o):
            if isinstance(o, np.ndarray):
                o = np.ascontiguousarray(o)
                return {b"__ndarray__": True, b"data": o.tobytes(), b"dtype": o.dtype.str, b"shape": o.shape}
            raise TypeError(type(o))
        return msgpack.packb(obj, default=default)

    @staticmethod
    def _unpack(data: bytes):
        import msgpack
        import numpy as np

        def hook(d):
            if d.get(b"__ndarray__") or d.get("__ndarray__"):
                g = lambda k: d.get(k.encode(), d.get(k))
                dtype = g("dtype")
                return np.frombuffer(g("data"), dtype=np.dtype(dtype.decode() if isinstance(dtype, bytes) else dtype)
                                     ).reshape(g("shape"))
            return d
        return msgpack.unpackb(data, object_hook=hook, raw=False, strict_map_key=False)

    def infer(self, inp: dict, extra: dict):
        import numpy as np

        obs = {"observation/image": np.asarray(inp["pil"], dtype=np.uint8),
               "observation/joint_position": np.zeros(7, dtype=np.float32),
               "observation/gripper_position": np.zeros(1, dtype=np.float32),
               "prompt": inp["prompt"], "session_id": "bench", "seed": POLICY["seed"],
               "sampling_params": {"num_inference_steps": POLICY["steps"]}, **extra}
        self.ws.send(self._pack(obs))
        reply = self._unpack(self.ws.recv())
        if isinstance(reply, dict) and reply.get("type") == "error":
            raise RuntimeError(reply.get("message"))
        return reply


# ---------------------------------------------------------------- diffusers baseline

class DiffusersRunner:
    def __init__(self, task: str, offload: str):
        import torch
        from generate import load_pipeline, set_flow_shift

        self.torch, self.task = torch, task
        self.pipe = load_pipeline(MODEL[task], offload)
        set_flow_shift(self.pipe, I2V["shift"] if task == "i2v" else POLICY["shift"])

    def __call__(self, inp: dict):
        torch = self.torch
        gen = torch.Generator(device="cuda").manual_seed(0)
        if self.task == "i2v":
            from diffusers.utils import load_image

            image = load_image(image_open(inp["image"]))
            out = self.pipe(prompt=inp["prompt"], negative_prompt=inp["negative"], image=image,
                            num_frames=I2V["frames"], height=I2V["height"], width=I2V["width"],
                            fps=float(I2V["fps"]), num_inference_steps=I2V["steps"],
                            guidance_scale=I2V["guidance"], generator=gen,
                            add_resolution_template=False, add_duration_template=False)
            torch.cuda.synchronize()
            return out.video
        from diffusers import CosmosActionCondition

        out = self.pipe(prompt=inp["prompt"],
                        action=CosmosActionCondition(mode="policy", chunk_size=POLICY["chunk"],
                                                     domain_name="droid_lerobot", resolution_tier=480,
                                                     image=inp["pil"], view_point="concat_view"),
                        fps=POLICY["fps"], num_inference_steps=POLICY["steps"],
                        guidance_scale=POLICY["guidance"], generator=gen, use_system_prompt=False,
                        output_type="latent")
        torch.cuda.synchronize()
        return out.action[0].float().cpu().tolist()


def image_open(data: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(data)).convert("RGB")


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True, choices=["vllm", "sglang", "nim", "diffusers"])
    parser.add_argument("--task", required=True, choices=["i2v", "policy"])
    parser.add_argument("--url")
    parser.add_argument("--container", help="docker container name, for startup time and host memory")
    parser.add_argument("--label", default="default", help="configuration name stored with the result")
    parser.add_argument("--extra", default="{}", help="JSON merged into the engine's extra params")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--offload", default="none", help="diffusers only")
    parser.add_argument("--ready-timeout", type=float, default=3600)
    args = parser.parse_args()

    url = args.url or DEFAULT_URL.get(args.engine, "")
    extra = json.loads(args.extra)
    inp = i2v_inputs() if args.task == "i2v" else policy_inputs()
    BENCH.mkdir(parents=True, exist_ok=True)
    result: dict = {"engine": args.engine, "task": args.task, "label": args.label, "model": MODEL[args.task],
                    "settings": I2V if args.task == "i2v" else POLICY, "extra": extra,
                    "time": datetime.now().isoformat(timespec="seconds")}

    if args.engine == "diffusers":
        result["gpu_idle_mib"] = gpu_used_mib()
        t0 = time.perf_counter()
        with Sampler(None) as load_s:
            call = DiffusersRunner(args.task, args.offload)
        result["startup_s"] = round(time.perf_counter() - t0, 1)
        send = call
    else:
        result["startup_s"] = wait_ready(args.engine, url, args.container, args.ready_timeout)
        result["gpu_idle_mib"] = None
        session = requests.Session()
        if args.task == "i2v":
            def send(i):
                return request_i2v(args.engine, session, url, i, extra)
        else:
            def send(i):
                return request_policy(args.engine, session, url, i, extra)
        load_s = None
    result["gpu_loaded_mib"] = gpu_used_mib()

    for i in range(args.warmup):
        t0 = time.perf_counter()
        send(inp)
        print(f"warmup {i}: {time.perf_counter() - t0:.2f} s", flush=True)

    latencies, output = [], None
    with Sampler(args.container) as s:
        for i in range(args.runs):
            t0 = time.perf_counter()
            out = send(inp)
            latencies.append(round(time.perf_counter() - t0, 3))
            print(f"run {i}: {latencies[-1]:.2f} s", flush=True)
            output = output if output is not None else out

    result.update(latencies_s=latencies, median_s=statistics.median(latencies),
                  gpu_peak_mib=max(s.gpu_mib, load_s.gpu_mib if load_s else 0), gpu_util_peak=s.gpu_util,
                  host_anon_peak_gib=round(s.anon_bytes / 1024**3, 2) if s.cgroup else None)
    if args.engine == "diffusers":
        import resource

        result["host_rss_peak_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)

    stem = BENCH / f"{args.engine}_{args.task}_{args.label}"
    if args.task == "i2v":
        if isinstance(output, bytes):
            stem.with_suffix(".mp4").write_bytes(output)
        else:
            from diffusers.utils import export_to_video

            export_to_video(output, str(stem.with_suffix(".mp4")), fps=I2V["fps"], macro_block_size=1)
        result["output"] = str(stem.with_suffix(".mp4").relative_to(ROOT))
        clip = I2V["frames"] / I2V["fps"]
        result["real_time_factor"] = round(clip / result["median_s"], 3)
    else:
        stem.with_suffix(".json").write_text(json.dumps(output))
        result["output"] = str(stem.with_suffix(".json").relative_to(ROOT))
        budget = POLICY["chunk"] / POLICY["fps"]
        result["real_time_factor"] = round(budget / result["median_s"], 3)

    with open(BENCH / "results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
