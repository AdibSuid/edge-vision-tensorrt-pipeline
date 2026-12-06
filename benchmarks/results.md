# Benchmark Results — YOLO11s on Jetson Orin Nano Super

_Generated 2026-12-07 03:30 by `python3 -m src.benchmark`._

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
| YOLO11s PyTorch FP32 | 1 | saturate | 34.7 | 34.7 | 22.75 / 25.11 | 68.2 | 1349 | 5043 | 75 | 17.61 | 1.19 |
| YOLO11s TensorRT FP16 | 1 | saturate | 76.5 | 76.5 | 6.99 / 8.54 | 50.1 | 1223 | 4920 | 56 | 14.89 | 1.19 |
| YOLO11s TensorRT INT8 | 1 | saturate | 92.7 | 92.7 | 4.87 / 6.14 | 49.6 | 1188 | 4931 | 46 | 12.77 | 1.48 |
| YOLO11s TensorRT INT8 | 4 | saturate | 85.8 | 21.5 | 4.98 / 6.41 | 65.3 | 1360 | 4969 | 43 | 13.86 | 2.09 |
| YOLO11s TensorRT FP32 | 1 | saturate | 50.6 | 50.6 | 13.46 / 15.67 | 59.1 | 1252 | 4930 | 68 | 17.16 | 1.20 |
| YOLO11s TensorRT INT8 (batch 4) | 4 | saturate, batch 4 | 118.6 | 29.7 | 14.05 / 16.35 | 93.5 | 1482 | 5017 | 46 | 15.32 | 2.09 |
| YOLO11s TensorRT INT8 | 4 | live | 86.3 | 21.6 | 4.99 / 6.44 | 48.1 | 1410 | 5043 | 44 | 13.95 | 2.08 |

## Pure GPU compute (`trtexec`, batch as built, no host↔device copies)

| Engine | Precision | Batch | GPU compute mean (ms) | median (ms) | p99 (ms) | Images/s |
|---|---|---|---|---|---|---|
| `yolo11s_fp32.engine` | FP32 | 1 | 13.09 | 12.96 | 15.22 | 76.4 |
| `yolo11s_fp16.engine` | FP16 | 1 | 6.66 | 6.57 | 8.20 | 150.2 |
| `yolo11s_int8.engine` | INT8 | 1 | 4.61 | 4.54 | 5.79 | 217.1 |
| `yolo11s_int8_entropy.engine` | INT8 | 1 | 4.66 | 4.59 | 5.85 | 214.7 |
| `yolo11s_int8_b4.engine` | INT8 | 4 | 13.27 | 13.03 | 15.31 | 301.5 |

## Detection fidelity vs PyTorch FP32 (held-out frames, IoU ≥ 0.5, same class)

| Model | Precision | Recall | F1 | Person recall | Mean \|Δconf\| | Detections (model / ref) |
|---|---|---|---|---|---|---|
| `yolo11s_fp32.engine` | 1.000 | 0.995 | 0.998 | 1.000 | 0.0004 | 215 / 216 |
| `yolo11s_fp16.engine` | 1.000 | 0.991 | 0.995 | 1.000 | 0.0014 | 214 / 216 |
| `yolo11s_int8.engine` | 0.797 | 0.907 | 0.848 | 0.992 | 0.0444 | 246 / 216 |
| `yolo11s_int8_entropy.engine` | 0.650 | 0.671 | 0.661 | 0.881 | 0.1602 | 223 / 216 |

## How to read this

* **saturate** rows run inference back-to-back on the newest frame of each stream (frames may repeat), i.e. pipeline *capacity*. **live** rows only process new frames (≤ 30 FPS per camera) and give real camera-to-result latency.
* **Inference** = model forward incl. input/output copies (CUDA-synchronised). **Frame latency** = appsink arrival → detections ready (queueing + pre-process + inference + NMS).
* **Peak RSS** is the process; on Jetson, GPU memory is unified and largely outside RSS, so **Sys RAM peak** (tegrastats, whole board) is the safer capacity figure.
* **Power** = `VDD_IN` (total module input) from tegrastats.
* **Fidelity** has no ground-truth labels: it measures how closely each engine reproduces the PyTorch FP32 detections, which isolates quantisation error from model error.

Raw per-run JSON: `benchmarks/raw/`.
