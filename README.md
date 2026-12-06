# Edge Vision TensorRT Pipeline

Multi-stream edge AI video analytics on a **Jetson Orin Nano Super** (JetPack 6.2):
NVDEC hardware decoding → TensorRT YOLO → ByteTrack → zone alerts → MQTT → FastAPI/SQLite.

> Status: **Milestone 1** (infrastructure + hardware-decoded ingest) complete.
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
