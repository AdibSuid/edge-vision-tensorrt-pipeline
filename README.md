# Edge Vision TensorRT Pipeline

Multi-stream edge AI video analytics on a **Jetson Orin Nano Super** (JetPack 6.2):
NVDEC hardware decoding → TensorRT YOLO → ByteTrack → zone alerts → MQTT → FastAPI/SQLite.

> Status: **Milestones 1-2** complete (hardware-decoded ingest; TensorRT FP16/INT8 export + benchmarks).
> Full docs, benchmarks and demo GIF land in Milestone 4.

## Milestone 1 quickstart

```bash
# 1. Max performance (Orin Nano Super: MAXN_SUPER + locked clocks)
sudo ./scripts/enable_super_mode.sh

# 2. Fetch + normalise 4 sample CCTV clips (~70 MB download, no API key)
./scripts/download_samples.sh
docker compose up -d                    # MediaMTX only (MQTT = host mosquitto)
docker logs mediamtx | grep online      # expect cam1..cam4 "online"

# 3. Verify hardware-decoded ingest of all streams
python3 -m src.gst_reader --print-pipelines
python3 -m src.gst_reader --duration 20 --snapshot-dir snapshots

# (optional) live Tapo camera: fill .env, then run it on its own
cp .env.example .env && $EDITOR .env && set -a && source .env && set +a
python3 -m src.gst_reader --streams tapo
```

Example output (4 simulated 1080p30 H.264 streams, resized on the VIC to 720p):

```
cam     up      fps    recv   drop  reconn  age(s)  res        codec   last_error
---------------------------------------------------------------------------------
cam1    Y      30.0     286    285       0    0.01  1280x720   H264
cam2    Y      30.1     279    278       0    0.01  1280x720   H264
cam3    Y      30.1     286    285       0    0.00  1280x720   H264
cam4    Y      30.1     286    285       0    0.03  1280x720   H264
```

`drop` counts frames overwritten before a consumer read them; with no consumer
attached (smoke test) that's every frame - by design (`appsink drop=true max-buffers=1`).

## Ingest design notes

* **PyGObject, not `cv2.VideoCapture`** - pip's `opencv-python` (pulled in by
  Ultralytics) is built without GStreamer and shadows JetPack's OpenCV. Driving
  GStreamer directly also exposes the bus, so EOS/errors trigger reconnects instantly.
* **No CPU `videoconvert`** - `nvvidconv` (VIC) outputs BGRx; the alpha byte is
  dropped during the single NumPy copy each frame needs anyway.
* **Codec auto-detect** - `rtph264depay`/`rtph265depay` chosen from the RTSP SDP.
* **Reconnect** - EOS / error / >3 s stall → pipeline to NULL, handlers disconnected,
  backoff 1.0 s ×1.5 (cap 4 s). Measured: all streams back **~2.2 s** after
  `docker restart mediamtx`; RSS flat across 8 consecutive restarts.
* **malloc arenas capped** (`M_ARENA_MAX=2`) at import: per-pipeline GStreamer
  threads otherwise fragment new glibc arenas (+149 MB over 8 restarts → +22 MB).

## Milestone 2: TensorRT export & benchmarks

```bash
python3 scripts/extract_calib_frames.py --num-frames 300        # data/calib/ (gitignored)
python3 -m src.export_trt --precision fp32 fp16 int8              # models/yolo11s_{fp32,fp16,int8}.engine
python3 -m src.export_trt --precision int8 --batch-size 4         # optional batched 4-stream engine
python3 -m src.benchmark --suite standard extended --duration 300 \
    --trtexec models/yolo11s_fp32.engine models/yolo11s_fp16.engine models/yolo11s_int8.engine \
    --fidelity models/yolo11s_fp32.engine models/yolo11s_fp16.engine models/yolo11s_int8.engine
```

### Benchmark results

Jetson Orin Nano Super, MAXN_SUPER with locked clocks, TensorRT 10.7, live RTSP
1080p30 streams decoded on NVDEC, 640x640 input, 5 min per row in a fresh process
(saturate mode = back-to-back inference on the newest frame, i.e. capacity).
Full table with latency, GPU utilisation, `trtexec` and fidelity: [`benchmarks/results.md`](benchmarks/results.md).

| Model & Precision | Streams | Total FPS | Per-Stream FPS | Inference p99 (ms) | Peak RAM (MB, RSS) | Avg Power (W) |
|---|---|---|---|---|---|---|
| YOLO11s PyTorch FP32 | 1 | 35.1 | 35.1 | 24.99 | 1354 | 17.56 |
| YOLO11s TensorRT FP16 | 1 | 75.4 | 75.4 | 8.53 | 1250 | 14.79 |
| YOLO11s TensorRT INT8 | 1 | 93.4 | 93.4 | 6.05 | 1174 | 12.83 |
| YOLO11s TensorRT INT8 | 4 | 85.5 | 21.4 | 6.35 | 1422 | 13.90 |
| YOLO11s TensorRT INT8, batch 4 | 4 | **118.8** | **29.7** | 16.47 (per batch of 4) | 1515 | 15.42 |

Key findings:

* **INT8 = 2.7x PyTorch FP32 throughput at 27 % less power** (7.3 vs 2.0 FPS/W).
  Pure GPU compute (`trtexec`): FP32 13.5 ms -> FP16 6.5 ms -> INT8 4.55 ms.
* **4 real-time streams need batching.** Round-robin batch-1 inference tops out at
  21.4 FPS per camera: the GPU is only ~45 % busy and ~6 ms per frame goes to
  Python pre/post-processing (letterbox, NMS). A static batch-4 engine amortises
  that and reaches 29.7 FPS per camera, essentially 4 x 30 FPS.
* **INT8 accuracy cost is real but tolerable for people.** Against PyTorch FP32 on
  held-out frames: FP16 F1 0.995; INT8 F1 0.845 with person recall 0.984 (extra
  low-confidence detections of other classes).
* **MinMax beats Entropy calibration for YOLO**, as predicted: entropy-calibrated
  INT8 drops to F1 0.667 and person recall 0.889 (mean |Δconf| 0.160 vs 0.047).
* **Lock the clocks before benchmarking.** In the default 25 W mode the DVFS governor
  held the GPU at 306 MHz under Python-driven inference: INT8 measured 14 ms instead of 4.8 ms.

* **ONNX via Ultralytics, engines via the TensorRT 10 Python API** - INT8 is built
  with **FP16 fallback** (Ultralytics' exporter enables INT8 alone, so non-quantised
  layers fall back to FP32), a reusable calibration cache and a persistent timing cache.
  Engines keep Ultralytics' metadata header, so `YOLO("models/yolo11s_int8.engine")` just works.
* **MinMax calibration** by default: YOLO's `output0` concatenates pixel-scale box
  coordinates with 0-1 class scores; entropy calibration clips that range.
* Calibration frames are sampled evenly from the deployment clips at the ingest
  resolution (1280x720), so activation ranges match production input.
* `YOLO_AUTOINSTALL=False` is forced: Ultralytics would otherwise try to pip-install
  `onnxruntime-gpu` over JetPack's stack during ONNX export.

## Sample footage

`scripts/download_samples.sh` streams single camera views out of the
[NVIDIA PhysicalAI SDG-Warehouse](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes)
WebDataset shards (synthetic, photoreal; license OpenMDW-1.1) without downloading
whole 5 GB shards, then re-encodes them (1080p30 H.264, 1 s GOP, no B-frames).
One simulation run per clip: camera pose is randomised per run, so a single run
behaves like a fixed CCTV camera (stable zone polygons). Clips are not committed.

| Stream | File | Source view |
|---|---|---|
| cam1 | `warehouse_1.mp4` | box pickup, `cam_00` (aisle, worker + forklift) |
| cam2 | `warehouse_2.mp4` | warehouse fire, `ceiling_03` (wide ceiling CCTV) |
| cam3 | `loading_bay.mp4` | box pickup, `cam_04` (dock area, forklift + worker) |
| cam4 | `forklift_aisle.mp4` | forklift near-miss, `ceiling_00` (overhead) |

## Ports

| Service | Port | Note |
|---|---|---|
| MediaMTX RTSP | 8554 | `rtsp://<jetson>:8554/cam{1..4}` |
| Mosquitto MQTT | 1883 | host systemd `mosquitto` service (not containerised) |
