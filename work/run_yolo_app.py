#!/usr/bin/env python3
import argparse
import base64
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_MODEL = OUTPUTS_DIR / "yolo-best.pt"


def decode_image(payload):
    image_data = payload.get("image", "")
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    raw = base64.b64decode(image_data)
    encoded = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")
    return image


class YoloMediaPipeHandler(BaseHTTPRequestHandler):
    model = None
    model_path = DEFAULT_MODEL
    conf = 0.25
    imgsz = 320

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def send_json(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def send_static_file(self, file_path, include_body=True):
        content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_cors_headers()
        self.end_headers()
        if include_body:
            self.wfile.write(body)

    def resolve_static_path(self):
        parsed = urlparse(self.path)
        requested = "index.html" if parsed.path in ("", "/") else unquote(parsed.path.lstrip("/"))
        file_path = (OUTPUTS_DIR / requested).resolve()

        if not str(file_path).startswith(str(OUTPUTS_DIR.resolve())) or not file_path.is_file():
            return None
        return file_path

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_HEAD(self):
        file_path = self.resolve_static_path()
        if file_path is None:
            self.send_error(404, "Not found")
            return
        self.send_static_file(file_path, include_body=False)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self.send_json(200, {
                "ok": True,
                "model": str(self.model_path),
                "names": self.model.names,
                "conf": self.conf,
                "imgsz": self.imgsz,
            })
            return

        file_path = self.resolve_static_path()
        if file_path is None:
            self.send_error(404, "Not found")
            return
        self.send_static_file(file_path)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/detect":
            self.send_error(404, "Not found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            image = decode_image(payload)
            height, width = image.shape[:2]

            results = self.model.predict(
                source=image,
                imgsz=self.imgsz,
                conf=self.conf,
                verbose=False,
                device="cpu",
            )

            detections = []
            for box in results[0].boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                detections.append({
                    "label": self.model.names[class_id],
                    "classId": class_id,
                    "confidence": round(confidence, 4),
                    "x": x1,
                    "y": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                })

            self.send_json(200, {
                "ok": True,
                "imageWidth": width,
                "imageHeight": height,
                "detections": detections,
            })
        except Exception as error:
            self.send_json(500, {
                "ok": False,
                "error": str(error),
            })


def main():
    parser = argparse.ArgumentParser(description="Serve MediaPipe HTML with YOLO detect API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=320)
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")

    YoloMediaPipeHandler.model_path = model_path
    YoloMediaPipeHandler.conf = args.conf
    YoloMediaPipeHandler.imgsz = args.imgsz
    YoloMediaPipeHandler.model = YOLO(str(model_path))

    server = ThreadingHTTPServer((args.host, args.port), YoloMediaPipeHandler)
    print(f"Serving app: http://{args.host}:{args.port}/index.html")
    print(f"YOLO API: http://{args.host}:{args.port}/detect")
    print(f"Model: {model_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
