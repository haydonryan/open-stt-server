# CUDA image (CUDA 13.5 / Ubuntu 24.04)

`Dockerfile.cuda` builds the GPU variant of open-stt-server against NVIDIA CUDA
Toolkit 13.5 on Ubuntu 24.04. The builder compiles candle CUDA kernels with
`nvcc` 13.5; the runtime image ships CUDA 13.5 `cuBLAS`, `cuSOLVER`, and
`cuSPARSE`, and the binary links the cuBLAS/cuBLASLt libraries used by candle's
decoder GEMMs.

## Base images

| Stage | Image |
|---|---|
| Builder | `nvidia/cuda:13.5.0-devel-ubuntu24.04` |
| Runtime | `nvidia/cuda:13.5.0-runtime-ubuntu24.04` |

The builder installs Rust `1.100.1`, matching `rust-toolchain.toml`. `cudarc`
0.19.10 exposes CUDA 13.4 bindings; CUDA 13.5 is minor-version compatible with
the 13.4 API, so the builder sets `CUDARC_CUDA_VERSION=13040` and compiles the
newest supported bindings against the CUDA 13.5 toolkit.

## Compute-capability targets

`CUDA_COMPUTE_CAP` selects the PTX target used by candle-kernels:

| Build arg | PTX target | GPU family |
|---|---|---|
| `86` (default) | `compute_86` / `sm_86` | Ampere, Ada |
| `120` | `compute_120a` / `sm_120a` | Blackwell |

```bash
# Ampere/Ada
docker build -f Dockerfile.cuda --build-arg CUDA_COMPUTE_CAP=86 -t open-stt-server:cuda .

# Blackwell
docker build -f Dockerfile.cuda --build-arg CUDA_COMPUTE_CAP=120 -t open-stt-server:cuda-blackwell .
```

Docker Compose passes `CUDA_COMPUTE_CAP` through the CUDA profile:

```bash
CUDA_COMPUTE_CAP=120 docker compose --profile cuda up --build
```

## CUDA 13.5 features adopted

The CUDA 13.5 runtime image ships these library versions (verified from
`/usr/local/cuda/lib64`):

| Library | Version |
|---|---|
| cuBLAS / cuBLASLt | 13.10.0.20 |
| cuSOLVER | 12.4.1.2 |
| cuSPARSE | 12.9.4.2 |
| cuFFT | 12.5.0.14 |
| cuRAND | 10.4.5.25 |
| cudart / nvrtc | 13.5.37 |

Candle's decoder paths use cuBLAS GEMM for attention and feed-forward matrix
multiplications, so the binary links cuBLAS/cuBLASLt from CUDA 13.5 and adopts
its cuBLAS improvements (low-alignment BF16 GEMM scheduling, Ozaki-II SYRK/HERK
paths, grouped GEMM scheduling, and faster batched `getrs`). The runtime image
also ships cuSOLVER 13.5 (two-stage symmetric eigendecomposition, BF16x9 FP32
emulation math mode) and cuSPARSE 13.5 for kernels that need them.

CUDA 13.5 also adds the CUDA Math fast-math intrinsics `__sin2pif`,
`__cos2pif`, and `__sincos2pif`. Kernels compiled by the CUDA 13.5 builder use
the 13.5 libdevice and CUDA Math headers, so decoder and audio kernels can use
these intrinsics without changing the Rust API.

`CUDA_COMPUTE_CAP=120` selects `compute_120a`, enabling Blackwell
architecture-specific NVFP4/MXFP4 MMA instructions through the `a` suffix.

## Verification

The CUDA image is built on hosts without a GPU, so kernel compilation uses
`CUDA_COMPUTE_CAP` rather than `nvidia-smi` detection. Verify a build with:

```bash
docker build --progress=plain --build-arg CUDA_COMPUTE_CAP=86 \
  -f Dockerfile.cuda -t open-stt-server:cuda .
cid=$(docker create open-stt-server:cuda)
docker cp "$cid:/usr/local/bin/open-stt-server" /tmp/open-stt-server
docker rm "$cid"
strings /tmp/open-stt-server | grep -E '\.target sm_(86|120)'
```

For runtime smoke tests on a GPU host:

```bash
docker run --gpus all -p 8080:8080 \
  -v /path/to/huggingface-cache:/root/.cache/huggingface \
  -e OPEN_STT_MODELS=whisper-base \
  -e OPEN_STT_DOWNLOAD=true \
  open-stt-server:cuda
```

Batch transcription:

```bash
curl -s -X POST http://127.0.0.1:8080/v1/audio/transcriptions \
  -F 'file=@/tmp/jfk.flac' -F 'model=whisper-base'
```

The realtime WebSocket endpoint remains the Nemotron sidecar's
`GET /v1/realtime` (`docs/nemotron.md`); it is independent of the Rust CUDA
image and is verified separately.

## Measurements (2026-12-10)

Build host: Docker 29.9.3, no NVIDIA device (`/dev/nvidia*` absent), CUDA
13.5.0 toolkit (`nvcc` 13.5.37, Ubuntu 24.04.5).

| Build arg | PTX modules | PTX target | PTX ISA | Binary size | Image size | Build time |
|---|---|---|---|---|---|---|
| `86` | 10 | `.target sm_86` | 9.5 | 22,740,296 B (21.7 MiB) | 4.9 GB | 1581 s (26m21s) |
| `120` | 10 | `.target sm_120a` | 9.5 | 25,087,304 B (23.9 MiB) | 4.9 GB | 1139 s (18m59s) |

Image IDs recorded from the builds:

- `CUDA_COMPUTE_CAP=86`: `sha256:7f3a90906fcf6e5f9710c6b646a9b39627757cacdf7ac4ca23b1b9e2e869e725`
- `CUDA_COMPUTE_CAP=120`: `sha256:27991c41cd13fb602e32d4cdf545d49d615427d7ba6415496e32cdee5d68ca79`

Runtime smoke on the GPU-less host used the CUDA 120 image with
`OPEN_STT_FORCE_CPU=true` and `LD_LIBRARY_PATH=/usr/local/cuda/compat:...` so
the binary could load the compatibility driver library and exercise the CPU
fallback:

- `GET /health` → `{"status":"ok"}`.
- `GET /v1/models` → `whisper-tiny`.
- `POST /v1/audio/transcriptions` (11 s JFK FLAC, whisper-tiny) → HTTP 200 in
  9.10 s with the expected transcript text.

Batch smoke against the deployed endpoint:

- `POST https://stt.hnrglobal.com/v1/audio/transcriptions` (JFK FLAC,
  `model=whisper-1`) → HTTP 200 in 32.30 s with the expected transcript text.

Realtime WebSocket smoke against the running Nemotron sidecar on host port
10082:

- `GET /v1/realtime` upgrade → `session.created`, then `transcription.done`
  for a 2.0 s PCM16 stream; `compute_seconds` 1.985 s.

## Limitations

The build host has no NVIDIA device, so the compiled sm_86/sm_120a kernels were
not executed. GPU inference must be verified on a host with an NVIDIA driver and
GPU; the runtime smoke above covers CPU fallback and the HTTP/WebSocket surfaces.
