# Benchmark Results — YOLO11s on Jetson Orin Nano Super

_Generated 2026-12-07 01:56 by `python3 -m src.benchmark`._

| Environment | |
|---|---|
| L4T | R36 (release)  REVISION: 4.7 |
| Power mode | MAXN_SUPER (GPU 1020–1020 MHz, clocks locked: True) |
| TensorRT / PyTorch / Ultralytics | 10.7.0 / 2.5.0a0+872d972e41.nv24.08 / 8.4.7 |
| Input | N × RTSP 1080p30 H.264 → NVDEC → VIC resize 1280×720 → letterbox 640×640 |
| Duration | 300 s measured per row (after warm-up), fresh process per row |

## End-to-end throughput (live RTSP decode + inference + NMS)

| Model & Precision | Streams | Mode | Total FPS | Per-Stream FPS | Inference mean / p99 (ms) | Frame latency p99 (ms) | Peak RSS (MB) | Sys RAM peak (MB) | GPU util (%) | Avg Power (W) | Dets/frame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11s PyTorch FP32 | 1 | saturate | 35.1 | 35.1 | 22.45 / 24.99 | 67.4 | 1354 | 4814 | 76 | 17.56 | 1.19 |
| YOLO11s TensorRT FP16 | 1 | saturate | 75.4 | 75.4 | 6.93 / 8.53 | 51.3 | 1250 | 4821 | 54 | 14.79 | 1.19 |
| YOLO11s TensorRT INT8 | 1 | saturate | 93.4 | 93.4 | 4.79 / 6.05 | 47.8 | 1174 | 4794 | 46 | 12.83 | 1.48 |
| YOLO11s TensorRT INT8 | 4 | saturate | 85.5 | 21.4 | 4.96 / 6.35 | 60.4 | 1422 | 4906 | 44 | 13.90 | 2.09 |
| YOLO11s TensorRT FP32 | 1 | saturate | 49.2 | 49.2 | 14.03 / 16.28 | 60.0 | 1191 | 4727 | 70 | 17.31 | 1.20 |
| YOLO11s TensorRT INT8 (batch 4) | 4 | saturate, batch 4 | 118.8 | 29.7 | 14.25 / 16.47 | 84.1 | 1515 | 4945 | 46 | 15.42 | 2.10 |
| YOLO11s TensorRT INT8 | 4 | live | 85.5 | 21.4 | 4.97 / 6.43 | 48.8 | 1406 | 4929 | 44 | 13.89 | 2.09 |

## Pure GPU compute (`trtexec`, batch as built, no host↔device copies)

| Engine | Precision | Batch | GPU compute mean (ms) | median (ms) | p99 (ms) | Images/s |
|---|---|---|---|---|---|---|
| `yolo11s_fp32.engine` | FP32 | 1 | 13.54 | 13.29 | 15.74 | 73.8 |
| `yolo11s_fp16.engine` | FP16 | 1 | 6.54 | 6.45 | 8.08 | 152.9 |
| `yolo11s_int8.engine` | INT8 | 1 | 4.55 | 4.49 | 5.73 | 219.8 |
| `yolo11s_int8_entropy.engine` | INT8 | 1 | 4.65 | 4.58 | 5.85 | 215.2 |
| `yolo11s_int8_b4.engine` | INT8 | 4 | 13.35 | 13.11 | 15.66 | 299.5 |

## Detection fidelity vs PyTorch FP32 (held-out frames, IoU ≥ 0.5, same class)

| Model | Precision | Recall | F1 | Person recall | Mean \|Δconf\| | Detections (model / ref) |
|---|---|---|---|---|---|---|
| `yolo11s_fp32.engine` | 1.000 | 0.995 | 0.998 | 1.000 | 0.0004 | 215 / 216 |
| `yolo11s_fp16.engine` | 1.000 | 0.991 | 0.995 | 1.000 | 0.0014 | 214 / 216 |
| `yolo11s_int8.engine` | 0.790 | 0.907 | 0.845 | 0.984 | 0.0469 | 248 / 216 |
| `yolo11s_int8_entropy.engine` | 0.658 | 0.676 | 0.667 | 0.889 | 0.1604 | 222 / 216 |

## How to read this

* **saturate** rows run inference back-to-back on the newest frame of each stream (frames may repeat), i.e. pipeline *capacity*. **live** rows only process new frames (≤ 30 FPS per camera) and give real camera-to-result latency.
* **Inference** = model forward incl. input/output copies (CUDA-synchronised). **Frame latency** = appsink arrival → detections ready (queueing + pre-process + inference + NMS).
* **Peak RSS** is the process; on Jetson, GPU memory is unified and largely outside RSS, so **Sys RAM peak** (tegrastats, whole board) is the safer capacity figure.
* **Power** = `VDD_IN` (total module input) from tegrastats.
* **Fidelity** has no ground-truth labels: it measures how closely each engine reproduces the PyTorch FP32 detections, which isolates quantisation error from model error.

Raw per-run JSON: `benchmarks/raw/`.
