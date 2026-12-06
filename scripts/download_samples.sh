#!/usr/bin/env bash
# Fetch 4 warehouse CCTV clips and normalise them for MediaMTX `-c:v copy` looping.
#
# Source: NVIDIA PhysicalAI SDG-Warehouse (synthetic, photoreal, 1080p30 H.264)
#   https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes
#   License: OpenMDW-1.1 (https://openmdw.ai/). Clips stay local (videos/ is gitignored).
#
# The dataset ships as ~5 GB WebDataset tar shards. Tar is sequential and
# uncompressed, so we STREAM shard 00000 of each scenario over HTTPS, extract the
# first N runs' chosen camera view, then close the connection: ~20-120 MB per
# output clip instead of a 5 GB shard. No API key needed (dataset is not gated).
#
# Usage: ./scripts/download_samples.sh [--force] [--runs N]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIDEOS="$ROOT/videos"
RAW="$VIDEOS/.raw"
HF="https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes/resolve/main"
RUNS=1          # runs concatenated per clip. Keep 1: camera pose is randomised per
                # run, so >1 makes the "fixed CCTV" view jump (breaks polygon zones).
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1 ;;
        --runs)  RUNS="$2"; shift ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
    shift
done

# output name | shard path | camera regex (first match per run is taken)
# Camera naming differs per scenario: ceiling_NN (fire, near-miss) vs cam_NN (others).
CLIPS=(
  "warehouse_1|rgb/warehouse_box_pickup/box_pickup-rgb-00000.tar|\.cam_00\.rgb\.mp4$"
  "warehouse_2|rgb/warehouse_fire/fire-rgb-00000.tar|\.ceiling_03\.rgb\.mp4$"
  "loading_bay|rgb/warehouse_box_pickup/box_pickup-rgb-00000.tar|\.cam_04\.rgb\.mp4$"
  "forklift_aisle|rgb/forklift_human_nearmiss/nearmiss-rgb-00000.tar|\.ceiling_00\.rgb\.mp4$"
)

command -v ffmpeg >/dev/null || { echo "ffmpeg required" >&2; exit 1; }
command -v curl   >/dev/null || { echo "curl required" >&2; exit 1; }
mkdir -p "$RAW"

# Reads a tar stream on stdin; extracts the first $2 members matching regex $1
# (one per run/sample key) into $3, then exits (closing the HTTP stream early).
read -r -d '' EXTRACT_PY <<'PY' || true
import re, sys, tarfile, os, shutil
pattern, want, out_dir = re.compile(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
seen_keys, got = set(), 0
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tf:
    for m in tf:
        if not m.isfile() or not pattern.search(m.name):
            continue
        key = m.name.split(".", 1)[0]          # WebDataset sample key = run id
        if key in seen_keys:
            continue
        name = os.path.basename(m.name)
        if "/" in m.name or name.startswith("."):
            continue                           # never write outside out_dir
        with tf.extractfile(m) as src, open(os.path.join(out_dir, name), "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        seen_keys.add(key); got += 1
        print(f"    + {name} ({m.size / 2**20:.1f} MB)", flush=True)
        if got >= want:
            break
sys.exit(0 if got else 2)
PY

for spec in "${CLIPS[@]}"; do
    IFS='|' read -r name shard regex <<<"$spec"
    out="$VIDEOS/$name.mp4"
    if [[ -f "$out" && $FORCE -eq 0 ]]; then
        echo "[skip] $out exists (use --force to rebuild)"; continue
    fi
    dir="$RAW/$name"; rm -rf "$dir"; mkdir -p "$dir"
    echo "[fetch] $name <- $shard (first $RUNS runs matching $regex)"
    # curl gets SIGPIPE when python stops reading early (expected), so judge
    # success by the extractor's exit code only; disable errexit for the pipe.
    set +e +o pipefail
    curl -sSL --fail --retry 3 "$HF/$shard" 2> >(grep -v "(23) Failure writing" >&2) | python3 -I -c "$EXTRACT_PY" "$regex" "$RUNS" "$dir"
    rc=${PIPESTATUS[1]}
    set -e -o pipefail
    [[ $rc -eq 0 ]] || { echo "[error] no clip matched $regex in $shard" >&2; exit 1; }

    list="$dir/concat.txt"; : > "$list"
    for f in "$dir"/*.rgb.mp4; do printf "file '%s'\n" "$f" >> "$list"; done

    echo "[encode] $out"
    # H.264 High, 1080p30, 1 s GOP, no B-frames: fast keyframe lock after reconnect,
    # and safe for MediaMTX's `-c:v copy` loop.
    ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i "$list" \
        -an -c:v libx264 -preset slow -crf 23 -profile:v high -pix_fmt yuv420p \
        -g 30 -keyint_min 30 -sc_threshold 0 -bf 0 \
        -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30" \
        -movflags +faststart "$out"
    dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out")
    printf "[done] %s  %.1fs  %s\n" "$out" "$dur" "$(du -h "$out" | cut -f1)"
done

rm -rf "$RAW"
echo "All clips ready in $VIDEOS"
