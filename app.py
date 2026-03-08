"""
Smart Waste Analyser Dashboard
================================
Flask-based web dashboard for ESP32-CAM waste classification system.
Handles live camera feed, AI classification, analytics, and bin management.

Requirements:
    pip install flask flask-socketio opencv-python pillow requests numpy

Usage:
    python app.py
    Then open http://localhost:5000 in your browser.
"""

import os
import json
import time
import random
import base64
import threading
from datetime import datetime, timedelta
from collections import defaultdict, deque

from flask import Flask, render_template, jsonify, request, Response
from flask_socketio import SocketIO, emit

# ─────────────────────────────────────────────────
# App Initialisation
# ─────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "smartwaste-secret-2024"
socketio = SocketIO(app, cors_allowed_origins="*")

# ─────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────
CONFIG = {
    "esp32_ip": "192.168.1.100",       # Change to your ESP32-CAM IP
    "esp32_stream_port": 81,
    "esp32_capture_port": 80,
    "bin_capacity_kg": 20.0,
    "alert_threshold_pct": 80,
    "auto_refresh_sec": 5,
    "classification_model": "mock",    # 'mock' | 'local' | 'api'
    "api_endpoint": "",                # External ML API endpoint (optional)
}

# ─────────────────────────────────────────────────
# Waste Categories
# ─────────────────────────────────────────────────
WASTE_CATEGORIES = {
    "plastic":     {"label": "Plastic",      "color": "#00d4ff", "icon": "♻️",  "recyclable": True},
    "paper":       {"label": "Paper",        "color": "#f7c948", "icon": "📄",  "recyclable": True},
    "glass":       {"label": "Glass",        "color": "#4ade80", "icon": "🍶",  "recyclable": True},
    "metal":       {"label": "Metal",        "color": "#a78bfa", "icon": "🥫",  "recyclable": True},
    "organic":     {"label": "Organic",      "color": "#fb923c", "icon": "🍂",  "recyclable": False},
    "electronic":  {"label": "Electronic",   "color": "#f43f5e", "icon": "💾",  "recyclable": True},
    "hazardous":   {"label": "Hazardous",    "color": "#ef4444", "icon": "☢️",  "recyclable": False},
    "general":     {"label": "General",      "color": "#94a3b8", "icon": "🗑️", "recyclable": False},
}

# ─────────────────────────────────────────────────
# In-Memory State  (replace with a DB in production)
# ─────────────────────────────────────────────────
state = {
    "bin_fill_pct": 42.0,
    "total_items": 0,
    "last_detection": None,
    "camera_status": "offline",      # 'online' | 'offline' | 'error'
    "daily_counts": defaultdict(int),
    "hourly_timeline": deque(maxlen=24),
    "recent_detections": deque(maxlen=50),
    "session_start": datetime.now(),
}

# Seed some demo hourly data
for h in range(24):
    ts = (datetime.now() - timedelta(hours=23 - h)).strftime("%H:00")
    state["hourly_timeline"].append({
        "hour": ts,
        "plastic": random.randint(0, 15),
        "paper": random.randint(0, 12),
        "organic": random.randint(0, 18),
        "metal": random.randint(0, 5),
        "glass": random.randint(0, 8),
        "other": random.randint(0, 6),
    })

# ─────────────────────────────────────────────────
# Mock Classifier  (replace with real model / API)
# ─────────────────────────────────────────────────
def classify_image_mock(image_bytes=None) -> dict:
    """
    Simulates waste classification. Replace with:
      - A local TensorFlow/PyTorch model
      - An external REST API call
      - On-device ESP32 inference result
    """
    category = random.choices(
        list(WASTE_CATEGORIES.keys()),
        weights=[25, 20, 10, 10, 18, 5, 3, 9],
        k=1
    )[0]
    confidence = round(random.uniform(0.72, 0.99), 2)
    return {
        "category": category,
        "confidence": confidence,
        "timestamp": datetime.now().isoformat(),
        "meta": WASTE_CATEGORIES[category],
    }


def classify_image(image_bytes: bytes) -> dict:
    """Entry point for classification — swaps between strategies."""
    if CONFIG["classification_model"] == "mock":
        return classify_image_mock(image_bytes)
    # ── Local model ──────────────────────────────
    # elif CONFIG["classification_model"] == "local":
    #     from model import predict
    #     return predict(image_bytes)
    # ── External API ─────────────────────────────
    # elif CONFIG["classification_model"] == "api":
    #     import requests
    #     r = requests.post(CONFIG["api_endpoint"], files={"image": image_bytes})
    #     return r.json()
    return classify_image_mock()


# ─────────────────────────────────────────────────
# ESP32-CAM Integration
# ─────────────────────────────────────────────────
def fetch_esp32_frame() -> bytes | None:
    """
    Fetch a single JPEG frame from the ESP32-CAM.
    Returns raw bytes or None on failure.
    """
    try:
        import requests as req
        url = f"http://{CONFIG['esp32_ip']}:{CONFIG['esp32_capture_port']}/capture"
        resp = req.get(url, timeout=3)
        if resp.status_code == 200:
            state["camera_status"] = "online"
            return resp.content
    except Exception as e:
        state["camera_status"] = "offline"
        print(f"[ESP32] Frame fetch error: {e}")
    return None


def esp32_mjpeg_stream():
    """
    Proxy the ESP32-CAM MJPEG stream to the browser.
    Falls back to a placeholder when camera is offline.
    """
    while True:
        frame = fetch_esp32_frame()
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        else:
            # Serve a tiny placeholder so the <img> tag never breaks
            placeholder = _get_placeholder_frame()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"
            )
        time.sleep(0.1)


def _get_placeholder_frame() -> bytes:
    """Generate a minimal JPEG placeholder when camera is offline."""
    try:
        import numpy as np
        import cv2
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[:] = (20, 20, 30)
        cv2.putText(img, "Camera Offline", (60, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 212, 255), 2)
        _, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()
    except ImportError:
        # Minimal valid 1×1 grey JPEG
        return (
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
            b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
            b"\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\x1e\x1f"
            b"-41524:47=84:9=,>FZn\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
            b"\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00"
            b"\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
            b"\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04"
            b"\x04\x00\x00\x01}\x01\x02\x03\x00\x04\x11\x05\x12!1A\x06\x13Qa"
            b"\x07\"q\x142\x81\x91\xa1\x08#B\xb1\xc1\x15R\xd1\xf0$3br"
            b"\x82\t\n\x16\x17\x18\x19\x1a%&'()*456789:CDEFGHIJ"
            b"STUVWXYZcdefghijstuvwxyz\x83\x84\x85\x86\x87\x88\x89\x8a"
            b"\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7"
            b"\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4"
            b"\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda"
            b"\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf1\xf2\xf3\xf4\xf5"
            b"\xf6\xf7\xf8\xf9\xfa\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb"
            b"\xd5P\x00\x00\x00\x1f\xff\xd9"
        )


# ─────────────────────────────────────────────────
# Background: Auto-Detection Loop
# ─────────────────────────────────────────────────
def auto_detection_loop():
    """
    Periodically fetch a frame, classify it, and broadcast
    the result to all connected WebSocket clients.
    """
    while True:
        time.sleep(CONFIG["auto_refresh_sec"])
        frame = fetch_esp32_frame()
        result = classify_image(frame)
        _record_detection(result)
        socketio.emit("new_detection", _build_detection_payload(result))
        socketio.emit("state_update", _build_state_payload())


def _record_detection(result: dict):
    cat = result["category"]
    state["daily_counts"][cat] += 1
    state["total_items"] += 1
    state["last_detection"] = result
    state["bin_fill_pct"] = min(100.0, state["bin_fill_pct"] + random.uniform(0.3, 1.2))
    state["recent_detections"].appendleft({
        "id": state["total_items"],
        "category": cat,
        "label": result["meta"]["label"],
        "icon": result["meta"]["icon"],
        "color": result["meta"]["color"],
        "confidence": result["confidence"],
        "recyclable": result["meta"]["recyclable"],
        "time": datetime.now().strftime("%H:%M:%S"),
    })


def _build_detection_payload(result: dict) -> dict:
    return {
        "category": result["category"],
        "label": result["meta"]["label"],
        "confidence": result["confidence"],
        "color": result["meta"]["color"],
        "icon": result["meta"]["icon"],
        "recyclable": result["meta"]["recyclable"],
        "time": datetime.now().strftime("%H:%M:%S"),
    }


def _build_state_payload() -> dict:
    return {
        "bin_fill_pct": round(state["bin_fill_pct"], 1),
        "total_items": state["total_items"],
        "camera_status": state["camera_status"],
        "daily_counts": dict(state["daily_counts"]),
        "recent_detections": list(state["recent_detections"])[:20],
        "alert": state["bin_fill_pct"] >= CONFIG["alert_threshold_pct"],
    }


# ─────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
                           config=CONFIG,
                           categories=WASTE_CATEGORIES)


@app.route("/api/state")
def api_state():
    """Full state snapshot for initial page load."""
    return jsonify(_build_state_payload())


@app.route("/api/hourly")
def api_hourly():
    """Hourly detection timeline data for charts."""
    return jsonify(list(state["hourly_timeline"]))


@app.route("/api/categories")
def api_categories():
    return jsonify(WASTE_CATEGORIES)


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        for key in ("esp32_ip", "alert_threshold_pct", "auto_refresh_sec"):
            if key in data:
                CONFIG[key] = data[key]
        return jsonify({"status": "ok", "config": CONFIG})
    return jsonify(CONFIG)


@app.route("/api/capture", methods=["POST"])
def api_capture():
    """
    Manually trigger a single capture + classification.
    Accepts optional base64 image upload (e.g. from mobile).
    """
    image_bytes = None
    if request.content_type and "multipart" in request.content_type:
        f = request.files.get("image")
        if f:
            image_bytes = f.read()
    elif request.is_json:
        body = request.get_json()
        b64 = body.get("image_b64", "")
        if b64:
            image_bytes = base64.b64decode(b64)

    result = classify_image(image_bytes)
    _record_detection(result)
    socketio.emit("new_detection", _build_detection_payload(result))
    socketio.emit("state_update", _build_state_payload())
    return jsonify({"status": "ok", "result": _build_detection_payload(result)})


@app.route("/api/reset_bin", methods=["POST"])
def api_reset_bin():
    """Mark bin as emptied."""
    state["bin_fill_pct"] = 0.0
    state["daily_counts"].clear()
    socketio.emit("state_update", _build_state_payload())
    return jsonify({"status": "ok", "bin_fill_pct": 0})


@app.route("/video_feed")
def video_feed():
    """MJPEG stream proxied from ESP32-CAM."""
    return Response(
        esp32_mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ─────────────────────────────────────────────────
# WebSocket Events
# ─────────────────────────────────────────────────
@socketio.on("connect")
def on_connect():
    emit("state_update", _build_state_payload())
    emit("hourly_data", list(state["hourly_timeline"]))


@socketio.on("request_capture")
def on_request_capture():
    frame = fetch_esp32_frame()
    result = classify_image(frame)
    _record_detection(result)
    emit("new_detection", _build_detection_payload(result), broadcast=True)
    emit("state_update", _build_state_payload(), broadcast=True)


@socketio.on("reset_bin")
def on_reset_bin():
    state["bin_fill_pct"] = 0.0
    emit("state_update", _build_state_payload(), broadcast=True)


# ─────────────────────────────────────────────────
# Bootstrap
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    # Create templates/static dirs if missing
    os.makedirs("templates", exist_ok=True)
    os.makedirs("static/css", exist_ok=True)
    os.makedirs("static/js", exist_ok=True)

    # Start background detection thread
    t = threading.Thread(target=auto_detection_loop, daemon=True)
    t.start()

    print("=" * 55)
    print("  🗑️  Smart Waste Analyser Dashboard")
    print("  http://localhost:5000")
    print(f"  ESP32-CAM → http://{CONFIG['esp32_ip']}:{CONFIG['esp32_stream_port']}")
    print("=" * 55)

    socketio.run(app, host="0.0.0.0", port=5000, debug=False)
