import os
os.environ['GIT_PYTHON_REFRESH'] = 'quiet'  # Disable git check

from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import cv2
import numpy as np
import asyncio
from model_handler import HandGestureDetector
import base64
import json
import uuid
from typing import List
import uvicorn

# Import our custom model handler
from model_handler import HandGestureDetector

# Global variable for detector
detector = None
connected_clients: List[WebSocket] = []

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown events"""
    # Startup
    global detector
    try:
        print("🚀 Starting up Hand Gesture Detection API...")
        
        # Update this path to your actual model
        model_path = r"C:\Users\Admin\Downloads\hand gesture\backend\hand.safetensors"
        
        # If .safetensors doesn't work, try to find other formats
        if not os.path.exists(model_path):
            # Look for other model files
            possible_paths = [
                r"C:\Users\Admin\Downloads\hand gesture\backend\hand.pt",
                r"C:\Users\Admin\Downloads\hand gesture\backend\hand.pth",
                r"C:\Users\Admin\Downloads\hand gesture\backend\hand.onnx"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    print(f"✅ Found model at: {path}")
                    break
        
        detector = HandGestureDetector(model_path)
        print("✅ Model loaded successfully!")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("⚠️ Running in demo mode (dummy detector)")
    
    yield  # Server runs here
    
    # Shutdown
    print("🛑 Shutting down...")
    # Clean up resources if needed

# Create FastAPI app with lifespan
app = FastAPI(
    title="Hand Gesture Detection API",
    description="Real-time hand gesture detection using custom model",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Hand Gesture Detection API",
        "status": "running",
        "model_loaded": detector is not None,
        "endpoints": {
            "docs": "/docs (Swagger UI)",
            "redoc": "/redoc (ReDoc)",
            "health": "/health",
            "detect": "/detect/image (POST)",
            "websocket": "/ws/live (WebSocket)",
            "test": "/ws/test (Test WebSocket)"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": detector is not None,
        "connected_clients": len(connected_clients)
    }

@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """Process single image upload"""
    try:
        if detector is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Model not loaded", "demo_mode": True}
            )
        
        # Read image
        contents = await file.read()
        
        # Detect
        annotated_frame, detections = detector.detect_from_bytes(contents)
        
        if annotated_frame is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Invalid image format"}
            )
        
        # Encode result
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "success": True,
            "detections": detections,
            "annotated_image": f"data:image/jpeg;base64,{img_base64}",
            "count": len(detections),
            "timestamp": str(uuid.uuid4())[:8]
        }
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for real-time detection"""
    await websocket.accept()
    connected_clients.append(websocket)
    client_id = str(uuid.uuid4())[:8]
    
    print(f"📡 Client connected: {client_id}")
    
    try:
        while True:
            # Receive data
            data = await websocket.receive_text()
            json_data = json.loads(data)
            
            # Check if we have an image
            if "image" not in json_data:
                await websocket.send_json({"error": "No image data provided"})
                continue
            
            # Extract image data
            img_data = json_data["image"]
            if img_data.startswith("data:image"):
                # Remove data URL prefix
                img_data = img_data.split(",")[1]
            
            # Decode base64
            try:
                img_bytes = base64.b64decode(img_data)
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    await websocket.send_json({"error": "Failed to decode image"})
                    continue
                
                # Run detection
                if detector:
                    annotated_frame, detections = detector.detect(frame)
                else:
                    # Demo mode
                    annotated_frame = frame.copy()
                    h, w = frame.shape[:2]
                    cv2.putText(annotated_frame, "DEMO MODE", (w//2 - 100, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.putText(annotated_frame, "Install Git for YOLOv8", (w//2 - 150, 100),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Add dummy detection box
                    cv2.rectangle(annotated_frame, (100, 100), (300, 300), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, "open_palm: 0.85", (100, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    detections = [{
                        "bbox": [100.0, 100.0, 300.0, 300.0],
                        "confidence": 0.85,
                        "class": 0,
                        "class_name": "open_palm"
                    }]
                
                # Encode result
                _, buffer = cv2.imencode('.jpg', annotated_frame)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                
                # Send response
                await websocket.send_json({
                    "success": True,
                    "detections": detections,
                    "annotated_image": f"data:image/jpeg;base64,{img_base64}",
                    "count": len(detections),
                    "timestamp": json_data.get("timestamp", ""),
                    "frame_id": json_data.get("frame_id", ""),
                    "client_id": client_id
                })
                
            except Exception as e:
                print(f"❌ Processing error for client {client_id}: {e}")
                await websocket.send_json({
                    "error": f"Processing error: {str(e)[:100]}"
                })
                
    except WebSocketDisconnect:
        print(f"📡 Client disconnected: {client_id}")
        connected_clients.remove(websocket)
    except Exception as e:
        print(f"❌ WebSocket error for client {client_id}: {e}")
    finally:
        if websocket in connected_clients:
            connected_clients.remove(websocket)

@app.websocket("/ws/test")
async def test_websocket(websocket: WebSocket):
    """Simple test WebSocket"""
    await websocket.accept()
    print("✅ Test WebSocket connected")
    
    try:
        while True:
            data = await websocket.receive_text()
            print(f"📨 Test message received: {data}")
            
            await websocket.send_json({
                "message": "Received",
                "echo": data,
                "timestamp": str(uuid.uuid4()),
                "server_time": np.datetime64('now').astype(str)
            })
    except WebSocketDisconnect:
        print("❌ Test WebSocket disconnected")

@app.get("/test")
async def test_endpoint():
    """Test endpoint with sample response"""
    return {
        "status": "ok",
        "message": "API is working!",
        "model_loaded": detector is not None,
        "time": np.datetime64('now').astype(str)
    }

def main():
    """Main function to run the server"""
    port = int(os.getenv("PORT", 8000))
    
    print("\n" + "="*50)
    print("🤖 HAND GESTURE DETECTION SERVER")
    print("="*50)
    print(f"📍 Local URL:    http://localhost:{port}")
    print(f"📍 Network URL:  http://0.0.0.0:{port}")
    print(f"📍 WebSocket:    ws://localhost:{port}/ws/live")
    print("="*50)
    print("\n📌 Available endpoints:")
    print(f"   📄 API Docs:       http://localhost:{port}/docs")
    print(f"   ❤️  Health check:  http://localhost:{port}/health")
    print(f"   🧪 Test endpoint:  http://localhost:{port}/test")
    print(f"   📷 Image upload:   POST http://localhost:{port}/detect/image")
    print(f"   🔌 WebSocket test: ws://localhost:{port}/ws/test")
    print(f"   🔗 Live detection: ws://localhost:{port}/ws/live")
    print("="*50)
    print("\nPress Ctrl+C to stop the server\n")
    
    uvicorn.run(
        "app:app",  # Note: string import for reload/workers compatibility
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info"
    )

if __name__ == "__main__":
    main()