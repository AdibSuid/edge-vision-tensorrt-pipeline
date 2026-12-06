# Architecture & Engineering Notes

Single-node edge video analytics on a **Jetson Orin Nano Super 8 GB** (JetPack 6.2, L4T R36.4,
TensorRT 10.7, MAXN_SUPER). This document explains *why* the system is built the way it is;
every number here was measured on the device (raw data in [`benchmarks/`](benchmarks/)).

- [1. System overview](#1-system-overview)
- [2. Ingest: GStreamer, buffers and latency](#2-ingest-gstreamer-buffers-and-latency)
- [3. Reconnection and memory hygiene](#3-reconnection-and-memory-hygiene)
- [4. TensorRT: FP32 vs FP16 vs INT8](#4-tensorrt-fp32-vs-fp16-vs-int8)
- [5. Inference path: where the milliseconds go](#5-inference-path-where-the-milliseconds-go)
- [6. Tracking and deduplicated zone alerts](#6-tracking-and-deduplicated-zone-alerts)
- [7. Telemetry: MQTT and the API](#7-telemetry-mqtt-and-the-api)
- [8. Memory on a unified-memory SoC](#8-memory-on-a-unified-memory-soc)
- [9. Benchmarking methodology (and the DVFS trap)](#9-benchmarking-methodology-and-the-dvfs-trap)
- [10. Limitations and next steps](#10-limitations-and-next-steps)

---

## 1. System overview

```mermaid
flowchart LR
    subgraph Sources
        V[videos/*.mp4] -->|ffmpeg -c:v copy loop| M[MediaMTX<br/>RTSP :8554]
        T[Tapo / USB camera]
    end
    subgraph Pipeline["src/pipeline.py (one process)"]
        direction LR
        R1[GstStreamReader<br/>thread x N] -->|latest frame only| G[gather newest<br/>frame per stream]
        G --> D[GPU letterbox<br/>batch-4 INT8 TRT<br/>GPU NMS]
        D --> BT[ByteTrack<br/>per camera]
        BT --> Z[zone state<br/>machine]
        Z --> P[MQTT publisher]
        G -.-> RD[renderer thread<br/>--display / --save-demo]
    end
    M -->|RTSP/TCP| R1
    T -->|RTSP / V4L2| R1
    P -->|vision/alerts/cam QoS1<br/>vision/health retained<br/>vision/status LWT| B[(Mosquitto<br/>host :1883)]
    B --> A[FastAPI container<br/>:8000]
    A --> DB[(SQLite WAL<br/>data/telemetry.db)]
```

| Stage | Where it runs | Why |
|---|---|---|
| H.264/H.265 decode | NVDEC (`nvv4l2decoder`) | zero CPU decode; 4x 1080p30 is trivial for NVDEC |
| Colour convert + resize 1080p -> 720p | VIC (`nvvidconv`) | fixed-function, frees GPU and CPU |
| Letterbox 720p -> 640x640, normalise | GPU (torch) | was 9.1 ms/batch on CPU |
| YOLO11s inference | GPU, TensorRT INT8 (FP16 fallback), static batch 4 | one call per 4 camera frames |
| NMS | GPU (`torchvision.ops.batched_nms`) | was 8.7 ms/batch in Ultralytics' generic path |
| Tracking, zones, MQTT | CPU (Python) | cheap per frame, needs per-camera state |
| Demo rendering + mp4 encode | CPU, separate thread | Orin Nano has **no NVENC** |

## 2. Ingest: GStreamer, buffers and latency

```
rtspsrc protocols=tcp latency=100 drop-on-latency=true
  ! rtph26{4,5}depay ! h26{4,5}parse        # chosen at runtime from the RTSP SDP
  ! nvv4l2decoder enable-max-performance=1  # NVDEC -> NVMM surfaces
  ! nvvidconv                               # VIC: NV12 -> BGRx, 1920x1080 -> 1280x720
  ! video/x-raw,format=BGRx,width=1280,height=720
  ! appsink drop=true max-buffers=1 sync=false
```

**Why `appsink drop=true max-buffers=1 sync=false`.** Without it, appsink queues decoded frames
whenever Python falls behind. The queue drains at the consumer's rate, so every frame waits longer
than the last: latency drifts upward without bound (seconds after a few minutes), and memory grows
with it. With a one-slot, drop-oldest sink the reader thread always holds the *newest* frame,
`sync=false` stops the sink from pacing to timestamps, and slow inference turns into **dropped
frames** (counted per stream as `frames_dropped`) instead of **latency**. Measured end to end
(live mode, appsink arrival -> detections ready): p99 48.1 ms with 4 streams.

**Why one thread per camera.** Each stream owns its own `Gst.Pipeline` and bus. A camera that
hangs in a TCP connect or spews decode errors cannot stall the others (verified by
`test_dead_stream_does_not_affect_healthy_stream`: the healthy stream holds 30 FPS while a dead
one retries with backoff).

**Why PyGObject instead of `cv2.VideoCapture(gst_string, CAP_GSTREAMER)`.**
1. The `opencv-python` wheel that Ultralytics installs is built **without GStreamer** and shadows
   JetPack's OpenCV; `VideoCapture` silently fails to open the pipeline.
2. GStreamer's bus exposes **EOS and errors immediately**; `VideoCapture.read()` only tells you
   "no frame", so failure detection degrades to timeouts.

**Why no CPU `videoconvert`.** `nvvidconv` cannot emit packed 3-channel BGR, so the textbook
pipeline adds `videoconvert` (CPU) for BGRx -> BGR. Instead the reader maps the BGRx buffer and
drops the alpha byte during the single NumPy copy that is needed anyway to get the frame out of
GStreamer memory. The VIC resize to 1280x720 cuts that copy by 2.25x; the model letterboxes to
640 anyway, so the full 1080p frame carries no extra information for detection.

**Why TCP.** RTSP over UDP loses packets on busy Wi-Fi/LANs; a lost packet in an H.264 reference
frame corrupts every frame until the next keyframe. TCP trades a little latency for intact
frames. The sample clips are re-encoded with a 1 s GOP (`-g 30 -bf 0`) so a reconnecting reader
locks on within a second.

## 3. Reconnection and memory hygiene

```mermaid
stateDiagram-v2
    [*] --> Connecting: build pipeline, set PLAYING
    Connecting --> Streaming: first frame
    Connecting --> Backoff: bus ERROR / EOS / no frame in 6 s
    Streaming --> Backoff: bus ERROR / EOS / no frame for 3 s
    Backoff --> Connecting: wait 1.0 s x1.5 per failure (cap 4 s)<br/>reset to 1.0 s after a healthy session
    Streaming --> [*]: stop()
```

Teardown is the part that matters: set the pipeline to `NULL` and **wait** for the state change
(releases sockets, NVDEC contexts and NvBuf surfaces), disconnect every signal handler, flush the
bus, and only then build a new pipeline. A session counter gates callbacks, so a buffer that was
in flight during teardown can never be stored as a "new" frame.

Measured: `docker restart mediamtx` (SIGKILL, no grace) -> every stream streaming again in
**~2.2 s** (budget: 8 s); the full pipeline loses one 5 s health window and recovers on its own.

Two leaks found by restart loops (8 x 3 streams), both invisible to Python's object counts:

| Leak | Cause | Fix | RSS over 8 restarts |
|---|---|---|---|
| Whole pipelines never freed | `pad-added` closure captured the pipeline -> GClosure -> pipeline reference cycle that Python's GC cannot see | look the pipeline up from the signal's element; disconnect all handlers on teardown | +285 MB -> +149 MB |
| Slow RSS creep | each rebuilt pipeline spawns new streaming threads; glibc gives new threads new 64 MB malloc arenas, which fragment with multi-MB frame allocations | `mallopt(M_ARENA_MAX, 2)` at import | +149 MB -> **+23 MB (flat)** |

`tests/test_reconnect.py` keeps both fixed: single restart (spec), 3 consecutive restarts with an
RSS budget, and dead-stream isolation.

## 4. TensorRT: FP32 vs FP16 vs INT8

**Build path.** Ultralytics exports a static 1x3x640x640 (or 4x3x640x640) ONNX; the engine is
built with the TensorRT Python API rather than Ultralytics' exporter because:

* **INT8 needs an FP16 fallback.** Ultralytics sets only the INT8 flag, so every layer TensorRT
  cannot (or should not) quantise runs in **FP32**. Setting INT8 **and** FP16 lets those layers
  run in FP16.
* **Calibration and timing caches.** Calibration (300 frames, MinMax) is cached and reused;
  a persistent timing cache makes rebuilds of an already-timed shape fast (INT8 variant: 51 s
  warm vs 703 s cold). A new input shape (batch 4) still needs fresh tactic timing (~10 min).
* Engines keep Ultralytics' metadata header, so `YOLO("x.engine")` still works.

**Calibration data.** 300 frames sampled evenly across the four deployment clips, resized to the
ingest resolution (1280x720): activation ranges come from exactly the distribution the engine
will see.

**MinMax vs Entropy - measured, not assumed.** YOLO's single `output0` tensor concatenates box
coordinates (0-640 px) with class scores (0-1). Entropy calibration picks a clipping threshold
that minimises KL divergence for the bulk of the distribution, i.e. it clips the long tail, which
here is the box coordinates. Against PyTorch FP32 on 127 held-out frames:

| Engine | F1 vs FP32 | Person recall | Mean abs conf delta | GPU ms (trtexec) |
|---|---|---|---|---|
| FP32 | 0.998 | 1.000 | 0.0004 | 13.09 |
| FP16 | 0.995 | 1.000 | 0.0014 | 6.66 |
| INT8 MinMax | 0.848 | 0.992 | 0.044 | 4.61 |
| INT8 Entropy | 0.661 | 0.881 | 0.160 | 4.66 |

**The INT8 trade-off.** FP16 is numerically indistinguishable from FP32 for this model. INT8
is ~1.45x faster than FP16 in pure GPU time and keeps person recall at 0.99 versus FP32, but
adds extra low-confidence detections (precision vs FP32 0.80). For person-in-zone alerts that is
acceptable because (a) only `person/car/truck` are kept, (b) alerts require `enter_frames`
consecutive in-zone frames on a *tracked* object, and (c) ByteTrack's activation threshold filters
one-frame blips. If precision mattered more, the next steps would be per-layer precision
constraints (keep the detection head in FP16) or explicit QDQ quantisation (TensorRT 10 deprecates
implicit calibration; NVIDIA ModelOpt is the replacement).

**Build clock doesn't matter (here).** Engines were first built at 25 W (GPU capped at 918 MHz)
and later rebuilt in MAXN_SUPER (1020 MHz, same TPC mask). TensorRT stops warning about a device
mismatch, but `trtexec` throughput moved by only -2 % to +3 % (noise): kernel *selection* was the
same; only the clock differs.

## 5. Inference path: where the milliseconds go

The first working pipeline (Ultralytics `YOLO.predict`, batch-4 INT8 engine) reached only
**86 FPS** across 4 cameras with the GPU ~45 % busy. Profiling one 4-frame call:

| Stage | `YOLO.predict` | `src/detector.py` |
|---|---|---|
| Pre-process (letterbox 4x 720p -> 640) | 9.1 ms (CPU, cv2) | 4.8 ms (upload + GPU resize/pad) |
| TensorRT inference (batch 4) | 13.5 ms | 13.4 ms |
| Post-process (NMS + result objects) | 8.7 ms (80-class loop, `Results`) | 2.6 ms (3 classes, one `batched_nms`) |
| **Total per 4 frames** | **31.8 ms** | **20.9 ms** |

Same detections (87/87 matched at IoU >= 0.9; mean confidence difference 0.02 from bilinear
rounding). The NMS trick: slice only the configured class rows before the max-score reduction,
filter the whole batch at once, and run a single class- *and* image-aware `batched_nms`
(group id = image x num_classes + class), with one device->host copy per batch.

Other hot-path decisions:

* **Batch = cameras.** `trtexec`: batch 4 = 13.3 ms vs 4 x 4.6 ms at batch 1 -> 301 vs 217
  images/s. More importantly it amortises per-call Python overhead 4x: round-robin batch-1 tops
  out at 85.8 FPS (4 streams), batched at 118.6 FPS.
* **Gathering.** The loop takes the newest unseen frame from each stream and waits at most 40 ms
  (from the first fresh frame) for the rest; missing slots are padded. A dead camera costs one
  padded slot, never a stall.
* **Rendering in its own thread.** Drawing + CPU mp4 encode in the loop cut throughput from
  114 to 57 FPS; in a thread (OpenCV releases the GIL) the cost is not measurable.

Result: **111-118 FPS** across 4x 30 FPS cameras (~29 FPS each) with tracking, zones, MQTT and
demo recording on.

## 6. Tracking and deduplicated zone alerts

One `ByteTrack` per camera (track ids are per stream). Zones are polygons in **normalised**
coordinates (resolution-independent), tested against each box's **bottom-centre** anchor (where
the person stands, not where their head is).

```mermaid
stateDiagram-v2
    [*] --> Outside
    Outside --> Inside: anchor in zone for enter_frames (2) consecutive frames<br/>-> ALERT, unless same track alerted < cooldown (30 s) ago
    Inside --> Outside: anchor outside for exit_frames (5) consecutive frames
    Inside --> Purged: track unseen for TTL (10 s)
    Outside --> Purged: state dropped once fully outside
```

State is keyed by `(tracker_id, zone)`:

* **once per entry, never per frame**: the alert fires on the Outside -> Inside transition only;
* **`exit_frames` hysteresis**: a box jittering across the zone edge does not re-arm the alert;
* **per-track cooldown**: stepping out and back in within 30 s does not re-alert;
* **first seen inside counts as an entry** (the intrusion began while untracked/occluded);
* **bounded memory**: state for tracks unseen for 10 s is purged; occupancy only counts tracks
  seen in the last 0.5 s, so a lost track never shows as "present".

15 unit tests (`tests/test_tracker_zones.py`) cover each rule without a GPU.

*Looping-footage artifact:* when an MP4 loops, people jump back to their start position and
ByteTrack (correctly) starts new tracks, so cam2-cam4 re-alert once per loop. cam1's stationary
worker keeps tracker #1 across loops and alerts exactly once.

## 7. Telemetry: MQTT and the API

| Topic | QoS / retain | Why |
|---|---|---|
| `vision/alerts/{cam_id}` | 1 / no | alerts must not be lost on a broker blip; at-least-once |
| `vision/health` (5 s) | 0 / **retained** | latest value is what matters; new subscribers get it instantly |
| `vision/status` | 1 / retained + **Last Will** | `offline` is published by the broker if the pipeline dies |

The publisher runs paho's network loop in a background thread with bounded queueing
(1000 messages) and auto-reconnect, so a broker outage never blocks inference.

The API container turns **at-least-once delivery into exactly-once storage**: `event_id` (UUID4)
is the primary key and inserts are `INSERT OR IGNORE` (verified by replaying alerts: 3 duplicates,
0 new rows). Messages are validated with pydantic; malformed ones are counted and dropped.
`/health` computes staleness from the snapshot's own timestamp, because a retained message from
a pipeline that died hours ago is delivered *instantly* on subscribe and would otherwise look
fresh. SQLite runs in WAL mode so API reads never block MQTT writes; health history is pruned
after 7 days.

## 8. Memory on a unified-memory SoC

Orin shares 8 GB LPDDR5 between CPU and GPU. Process RSS (psutil) covers host allocations and
part of the CUDA/TensorRT mappings, but not all GPU allocations; the honest capacity figure is
**system RAM used** from `tegrastats`.

| | Process RSS | System RAM used (whole board) |
|---|---|---|
| Idle board (desktop, Docker, MediaMTX) | - | ~3.7 GB |
| Benchmark, INT8, 4 streams | 1360 MB | 4969 MB |
| Full pipeline (4 streams, tracking, MQTT) | ~1.5 GB, flat over runs and restarts | - |

Per-stream cost is small: ~2.7 MB per 720p BGR frame copy, NVDEC surfaces in NVMM, and a fixed
TensorRT engine (12 MB INT8 plan). The CUDA context, PyTorch and TensorRT libraries dominate RSS.

## 9. Benchmarking methodology (and the DVFS trap)

* Every row runs in a **fresh process** (clean CUDA context, honest peak RSS), against **live
  RTSP streams** (NVDEC/VIC and frame copies included), for 5 minutes after 15 s of warm-up.
* **saturate** mode measures capacity (inference back-to-back on the newest frame); **live**
  mode processes only new frames and measures camera-to-result latency.
* `tegrastats` supplies GPU utilisation, `VDD_IN` (total module power) and system RAM;
  `trtexec` supplies pure GPU compute.
* **Lock the clocks.** In the default 25 W mode the DVFS governor held the GPU at its **306 MHz
  minimum** during Python-driven inference (the GPU was only ~60 % busy), so INT8 measured 14 ms
  instead of 4.8 ms - a 3x error that looks like a software problem. `trtexec` hides this because
  it saturates the GPU and the governor ramps up. All published numbers use MAXN_SUPER with
  `jetson_clocks` (GPU 1020 MHz, CPU 1.73 GHz, EMC 3199 MHz).
* **Compare like with like.** Ultralytics `predict` letterboxes 16:9 frames to 640x384 for
  PyTorch models but 640x640 for static engines; the benchmark forces 640x640 everywhere
  (`rect=False`), otherwise PyTorch does ~40 % less work and the comparison is skewed.

## 10. Limitations and next steps

* **CPU-side Python is now the ceiling**, not the GPU (~45 % busy at full throughput). Options:
  DeepStream (`nvstreammux` + `nvinfer` keep frames in NVMM and never copy them to Python),
  or NvBufSurface -> CUDA zero-copy to skip the per-frame host copy.
* **INT8 precision**: explicit QDQ quantisation (ModelOpt) or keeping the detection head in FP16.
* **No hardware encoder on Orin Nano**: demo recording is CPU-bound (~11 FPS of 1280x720 grids).
* **Forklifts** are detected as COCO `truck`/`car` (or missed from overhead views). A
  fine-tuned model on the synthetic dataset's 2D boxes would add a real `forklift` class and
  enable person-near-forklift proximity rules.
* **Security**: the lab broker allows anonymous access on localhost; production needs TLS +
  credentials on Mosquitto and auth on the API.
