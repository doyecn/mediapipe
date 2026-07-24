#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
MPLCONFIGDIR=.matplotlib YOLO_CONFIG_DIR=.ultralytics \
  python3 work/run_yolo_app.py \
  --host 127.0.0.1 \
  --port 8000 \
  --model outputs/yolo-best.pt \
  --conf 0.25 \
  --imgsz 320
