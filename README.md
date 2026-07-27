# Hand Gesture Recognition

Real-time hand gesture recognition using a Vision Transformer (ViT) model with a FastAPI backend and web-based frontend.

---

## Problem

Traditional hand gesture recognition systems often rely on specialized hardware (depth cameras, gloves) or complex multi-stage pipelines. Many existing solutions use CNN-based architectures that struggle with:
- Variations in hand orientation and lighting
- Real-time performance on consumer hardware
- Scalability to multiple gesture classes
- Easy deployment across devices

## Solution

This project provides a complete end-to-end hand gesture recognition system:

- **Vision Transformer (ViT) Backend** — A custom ViT model that classifies 18 hand gestures directly from webcam frames, loaded from SafeTensors format weights
- **FastAPI Server** — High-performance async API with both REST (`/detect/image`) and WebSocket (`/ws/live`) endpoints for real-time inference
- **Interactive Web UI** — Live camera feed with bounding boxes, confidence scores, FPS counter, gesture library reference, and detection history
- **Cross-Platform** — Works entirely in the browser via WebSocket, no app installation needed

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend Framework | FastAPI (Python) |
| Model | Vision Transformer (ViT) with PyTorch |
| Model Format | SafeTensors |
| Image Processing | OpenCV |
| Frontend | HTML, CSS, JavaScript |
| Real-time Comms | WebSockets |
| Server | Uvicorn |

---

## Project Structure

```
hand-gesture/
├── backend/
│   ├── app.py              # FastAPI server (REST + WebSocket)
│   ├── model_handler.py    # ViT model loader + inference
│   ├── requirements.txt    # Python dependencies
│   ├── hand.safetensors    # Trained model weights (327 MB)
│   ├── test_vit.py         # Model test script
│   └── check_model.py      # Model inspection script
├── forntend/
│   ├── index.html          # Web UI layout
│   ├── style.css           # Styling
│   └── script.js           # Client-side WebSocket + camera logic
└── README.md
```

---

## Setup & Usage

### Prerequisites
- Python 3.9+
- Webcam

### Backend

```bash
cd backend
pip install -r requirements.txt
python app.py
```

The server starts at `http://localhost:8000` with interactive API docs at `http://localhost:8000/docs`.

### Frontend

Open `forntend/index.html` in any modern browser and click **Start Detection**.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info and available endpoints |
| `/health` | GET | Health check with model status |
| `/test` | GET | Simple API test |
| `/detect/image` | POST | Upload an image for gesture detection |
| `/ws/live` | WebSocket | Real-time detection stream |
| `/ws/test` | WebSocket | Echo test WebSocket |

---

## Gesture Classes (18)

open_palm, fist, peace, thumbs_up, thumbs_down, pointing, ok_sign, rock, call_me, stop, victory, love, fingers_crossed, shaka, metal, spiderman, gun, phone

---

## License

MIT
