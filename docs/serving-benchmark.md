# Serving Cosmos 3 on one RTX 5090: vLLM-Omni, SGLang and NIM

The same requests sent to three serving engines, with this repo's Diffusers scripts as the
baseline. All numbers were measured on this machine on 2026-12-02: one RTX 5090 (32 GB,
driver 595.99), 30 GiB system RAM, with about 2.9 GiB of the GPU held by the desktop session.

**Summary.** On Cosmos3-Edge both serving engines are faster than Diffusers. For
image-to-video, vLLM-Omni is fastest once FP8 weights and SeaCache are on (1.8x). For the
DROID robot policy, SGLang is fastest (2.2x), and both engines are about 3x faster than the
15 Hz control loop needs. NIM could not be measured: it needs an NGC API key, which this
machine does not have yet (see [NIM](#nim)).

## Results

### Cosmos3-Edge image-to-video

832x480, 121 frames (5 s at 24 fps), 20 steps, guidance 6.0, flow shift 12, seed 0, with
NVIDIA's example image and JSON prompts. These are the defaults of `scripts/generate.py`.

| Engine and configuration | Median per clip | vs Diffusers | Peak GPU memory | Notes |
|---|---:|---:|---:|---|
| Diffusers (`scripts/generate.py`) | 32.6 s | 1.00x | 14.4 GiB | baseline |
| vLLM-Omni, defaults | 23.6 s | 1.38x | 15.6 GiB | cuDNN attention, regional `torch.compile` |
| vLLM-Omni, `--quantization fp8` | 20.1 s | 1.63x | 13.0 GiB | FP8 weights |
| vLLM-Omni, FP8 + `--cache-backend sea_cache` | **17.8 s** | **1.83x** | 13.3 GiB | skips some transformer passes; approximate |
| SGLang, defaults | 22.7 s | 1.44x | 15.3 GiB | auto policy offloads VAE and encoders |
| SGLang, all components resident | 22.1 s | 1.48x | 14.7 GiB | `--component-residency all=resident --dit-cpu-offload false` |
| SGLang, resident + `--enable-torch-compile` | 22.4 s | 1.46x | 14.9 GiB | no gain |
| SGLang, `--quantization fp8` | fails | | | `out_dtype must be Half or BFloat16` |
| vLLM-Omni, FP8 attention (FlashInfer) | fails | | | kernel supports datacenter Blackwell only |
| NIM | not offered | | | NIM has no general-purpose Edge generator |

At the defaults, both engines spend about 17 s in the 20 denoising steps and about 5 s in
the VAE decode. SGLang's all-resident configuration cuts the denoising to 15.6 s. Even the
fastest configuration produces video at 0.28x real time: a 5-second clip takes about 18 s.

### Cosmos3-Edge-Policy-DROID

One 640x540 DROID observation (wrist view on top, two exterior views below) in, a 32-action
chunk out. 4 steps, guidance 3.0, flow shift 5.0, 15 Hz. This is the model card's real-time
setting and also the default of both NIM's `edge-droid` variant and vLLM-Omni's policy
server. A 32-action chunk at 15 Hz leaves a 2.13 s budget.

| Engine | Median per chunk (10 runs) | vs Diffusers | Real-time factor at 15 Hz | Peak GPU memory | Output |
|---|---:|---:|---:|---:|---|
| Diffusers (`CosmosActionCondition`, actions only) | 1.25 s | 1.00x | 1.71 | 10.5 GiB | `[32, 10]` |
| vLLM-Omni (OpenPI WebSocket) | 0.68 s | 1.83x | 3.14 | 9.8 GiB | `[32, 8]` joint positions |
| SGLang (`/v1/actions/generations`, all resident) | **0.56 s** | **2.24x** | **3.83** | 13.0 GiB | `[32, 10]` |
| NIM (`edge-droid`) | not run | | | | needs an NGC key |

The Diffusers baseline uses 5 runs. vLLM-Omni returns the checkpoint's 8-value joint-position
actions by default; SGLang and Diffusers return the 10-value end-effector form. The
denoising work is the same in both forms.

### Startup and host memory

| | Diffusers | vLLM-Omni | SGLang |
|---|---:|---:|---:|
| Container start to first ready response | 6 to 7 s (weights only, no server) | 39 to 48 s | 46 to 57 s |
| Host memory | 7.3 to 7.5 GiB peak RSS | 3.4 to 3.9 GiB anonymous | 3.4 to 3.9 GiB anonymous |

Both servers ran inside a `docker run --memory 16g` limit and never came near it. Their
startup includes a warmup request; vLLM-Omni's first real request still costs about 3 s
extra while `torch.compile` finishes.

## What does not work on an RTX 5090

- **FP8 attention in vLLM-Omni.** The Nano recipe's Blackwell setting
  (`FLASHINFER_ATTN` with `dtype_vo: fp8_e4m3`) uses a FlashInfer CuTe-DSL kernel built for
  sm_100 and sm_103 (B200, B300). The 5090 is sm_120, and server startup fails. FP8
  *weights* (`--quantization fp8`) work.
- **FP8 in SGLang.** `--quantization fp8` loads, but every request on Cosmos3-Edge fails
  with `out_dtype must be Half or BFloat16`.
- **SageAttention** would be the obvious low-precision attention for consumer Blackwell,
  but neither image ships it. Not tried.

## Setup notes

- **vLLM-Omni** (`vllm/vllm-omni:cosmos3`: vLLM 0.31.0, vLLM-Omni 0.32.dev2, torch 2.13).
  Image-to-video needs only `vllm serve nvidia/Cosmos3-Edge --omni --no-guardrails`. The
  DROID policy is served only over OpenPI's WebSocket (`/v1/realtime/robot/openpi`), and needs:
  `--deploy-config /usr/local/lib/python3.12/dist-packages/vllm_omni/deploy/cosmos3_policy_droid.yaml`;
  NVIDIA's `cosmos-framework` source on `PYTHONPATH` (`make framework`, then mount
  `third_party/cosmos-framework`); and `pyarrow` and `iopath`, which the image lacks. A
  two-line Dockerfile adds them:
  `FROM vllm/vllm-omni:cosmos3` / `RUN pip install pyarrow iopath`.
- **SGLang** (`lmsysorg/sglang:latest`, digest `sha256:02dea624…`: SGLang 1.0.0, torch 2.14.1).
  Cosmos 3 support is in the release; no nightly needed. Set `SGLANG_DISABLE_COSMOS3_GUARDRAILS=1`.
  With 28 GiB free, its automatic memory policy offloads the encoders and VAE.
  `--component-residency all=resident --dit-cpu-offload false` keeps everything on the GPU
  (Edge fits easily) and is slightly faster.
- **Docker** can now reach the GPU (the `nvidia` runtime is installed), so `make serve-*` should work.

## NIM

NIM's images are on `nvcr.io` and need an NGC API key. Even with one, this machine can run
little of it:

- There is no general Edge generator in NIM. The only Edge generator is the experimental
  `edge-droid` policy (15 GiB VRAM and 16 GiB host RAM floors), which fits here.
- Every Nano generator profile that fits a 32 GB card needs 35 to 64 GiB of host RAM. NIM
  enforces these floors at startup and refuses to start below them, so Nano cannot run on
  this 30 GiB machine.

## Caveats

- One seed, one prompt, one image. Engines do not turn the same seed into the same noise,
  so their clips differ in detail (18 to 19 dB PSNR against Diffusers). The scene and motion
  are the same in all of them (`outputs/bench/i2v_contact_sheet.jpg`).
- Within vLLM-Omni, FP8 and SeaCache clips score about 20 dB PSNR against vLLM-Omni's own BF16
  clip, and no defect is visible. No quality metric beyond that was run.
- GPU memory is the whole card from `nvidia-smi` minus about 2.9 GiB of desktop use. It
  includes the caching allocator's reserve, so it reads higher than `torch.cuda.max_memory_allocated`.
- One request at a time. Neither server was tested with concurrent requests or batching,
  where serving engines usually gain most over a script.

## Reproduce

`scripts/bench_serving.py` sends the requests and appends results to
`outputs/bench/results.jsonl`. Start one server at a time, then point the script at it:

```bash
# Diffusers baseline (no server)
python scripts/bench_serving.py --engine diffusers --task i2v

# vLLM-Omni image-to-video
docker run -d --name bench-vllm --gpus all --ipc host -p 127.0.0.1:8000:8000 --memory 16g \
  -v ~/.cache/huggingface:/root/.cache/huggingface vllm/vllm-omni:cosmos3 \
  vllm serve nvidia/Cosmos3-Edge --omni --host 0.0.0.0 --port 8000 --no-guardrails \
  --quantization fp8 --cache-backend sea_cache \
  --cache-config '{"sea_threshold": 0.2, "sea_max_consecutive_cached": 3}'
python scripts/bench_serving.py --engine vllm --task i2v --container bench-vllm --label fp8-seacache

# SGLang DROID policy
docker run -d --name bench-sglang --gpus all --ipc host -p 127.0.0.1:30000:30000 --memory 16g \
  -v ~/.cache/huggingface:/root/.cache/huggingface -e SGLANG_DISABLE_COSMOS3_GUARDRAILS=1 \
  lmsysorg/sglang:latest sglang serve --model-path nvidia/Cosmos3-Edge-Policy-DROID \
  --num-gpus 1 --host 0.0.0.0 --port 30000 --component-residency all=resident --dit-cpu-offload false
python scripts/bench_serving.py --engine sglang --task policy --container bench-sglang --runs 10 --label resident
```

## Sources

- [vLLM-Omni Cosmos3-Edge recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/cosmos3/Cosmos3-Edge.md) and [Cosmos3-Nano recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/cosmos3/Cosmos3-Nano.md)
- [SGLang Cosmos3 cookbook](https://docs.sglang.io/cookbook/diffusion/Cosmos/Cosmos3)
- [Cosmos3 NIM support matrix](https://docs.nvidia.com/nim/cosmos/latest/support-matrix.html) and [action (policy) API](https://docs.nvidia.com/nim/cosmos/latest/action.html)
- `nvidia/Cosmos3-Edge-Policy-DROID` model card, section "PBR", for the real-time policy setting
