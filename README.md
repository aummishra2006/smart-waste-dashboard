# 🗑️ Smart Waste Analyser Dashboard

A real-time web dashboard for an ESP32-CAM-based garbage classification system.
Detects and categorises waste (plastic, paper, glass, metal, organic, electronic, hazardous)
using a connected camera module with live streaming and WebSocket-powered analytics.

---

## 📁 Project Structure

```
smart_waste_dashboard/
├── app.py                  # Flask backend + ESP32 integration
├── requirements.txt        # Python dependencies
├── README.md
├── templates/
│   └── index.html          # Dashboard UI (Syne + DM Mono, dark theme)
└── static/
    └── placeholder.jpg     # (optional) offline camera placeholder
```

---

## ⚡ Quick Start

### 1 · Install dependencies
```bash
pip install -r requirements.txt
```

### 2 · Configure ESP32-CAM IP
Edit `app.py` and change:
```python
CONFIG = {
    "esp32_ip": "192.168.1.100",   # ← your ESP32's local IP
    ...
}
```

### 3 · Run the server
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## 🔌 ESP32-CAM Setup

Flash the ESP32-CAM with the standard **CameraWebServer** Arduino sketch
(available in Arduino IDE → File → Examples → ESP32 → Camera → CameraWebServer).

The dashboard expects:
| Endpoint | Purpose |
|---|---|
| `http://<ip>:80/capture` | Single JPEG capture |
| `http://<ip>:81/stream`  | MJPEG live stream |

Ensure the ESP32 and the server are on the **same Wi-Fi network**.

---

## 🧠 Swapping in a Real Classifier

The `classify_image()` function in `app.py` is designed as a drop-in replacement point.

### Option A — Local TensorFlow/Keras model
```python
# In app.py, replace classify_image() body:
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io

model = load_model("waste_model.h5")
CLASS_NAMES = ["glass","metal","organic","paper","plastic","electronic","hazardous","general"]

def classify_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).resize((224, 224))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, 0)
    probs = model.predict(arr)[0]
    idx = int(np.argmax(probs))
    category = CLASS_NAMES[idx]
    return {
        "category": category,
        "confidence": float(probs[idx]),
        "timestamp": datetime.now().isoformat(),
        "meta": WASTE_CATEGORIES[category],
    }
```

### Option B — External REST API
```python
import requests as req

def classify_image(image_bytes):
    r = req.post(
        CONFIG["api_endpoint"],
        files={"image": ("frame.jpg", image_bytes, "image/jpeg")},
        timeout=5
    )
    body = r.json()          # expects {"category": "...", "confidence": 0.95}
    category = body["category"]
    return {
        "category": category,
        "confidence": body["confidence"],
        "timestamp": datetime.now().isoformat(),
        "meta": WASTE_CATEGORIES[category],
    }
```

---

## 🌐 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET`  | `/`             | Dashboard UI |
| `GET`  | `/api/state`    | Full bin + detection state |
| `GET`  | `/api/hourly`   | 24-hour detection timeline |
| `GET`  | `/api/categories` | Waste category definitions |
| `GET/POST` | `/api/config` | Read / update configuration |
| `POST` | `/api/capture`  | Trigger manual capture (+ optional image upload) |
| `POST` | `/api/reset_bin`| Mark bin as emptied |
| `GET`  | `/video_feed`   | Proxied MJPEG stream |

### WebSocket Events (Socket.IO)
| Event (client→server) | Purpose |
|---|---|
| `request_capture`     | Trigger immediate classification |
| `reset_bin`           | Mark bin emptied |

| Event (server→client) | Payload |
|---|---|
| `new_detection`  | `{category, label, confidence, color, icon, recyclable, time}` |
| `state_update`   | Full state snapshot |
| `hourly_data`    | Array of 24 hourly buckets |

---

## 🎛️ Configuration Reference (`CONFIG` dict)

| Key | Default | Description |
|-----|---------|-------------|
| `esp32_ip` | `192.168.1.100` | ESP32-CAM local IP |
| `esp32_stream_port` | `81` | MJPEG stream port |
| `esp32_capture_port` | `80` | Capture snapshot port |
| `bin_capacity_kg` | `20.0` | Physical bin capacity |
| `alert_threshold_pct` | `80` | % fill level for alert |
| `auto_refresh_sec` | `5` | Auto-detection interval |
| `classification_model` | `mock` | `mock` / `local` / `api` |
| `api_endpoint` | `""` | External classifier URL |

---

## 🔒 Production Notes

- Replace the in-memory `state` dict with a proper DB (SQLite / PostgreSQL).
- Add authentication (Flask-Login) before exposing to a network.
- Use a production WSGI server: `gunicorn -k eventlet -w 1 app:app`.
- Store detection images to disk or S3 for audit/training purposes.
- Consider HTTPS (nginx reverse proxy) for remote access.

---

## 📄 Licence
MIT — free to use, modify, and deploy.
