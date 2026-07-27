class HandGestureDetector {
    constructor() {
        this.video = document.getElementById('webcam');
        this.overlay = document.getElementById('overlay');
        this.ctx = this.overlay.getContext('2d');
        this.startBtn = document.getElementById('start-btn');
        this.stopBtn = document.getElementById('stop-btn');
        this.screenshotBtn = document.getElementById('screenshot-btn');
        this.fpsCounter = document.getElementById('fps-counter');
        this.handCount = document.getElementById('hand-count');
        this.detectionFps = document.getElementById('detection-fps');
        this.avgConfidence = document.getElementById('avg-confidence');
        this.status = document.getElementById('status');
        this.detectionsList = document.getElementById('detections-list');
        this.historyGrid = document.getElementById('history-grid');
        this.connectionStatus = document.getElementById('connection-status');
        this.connectionText = document.getElementById('connection-text');
        
        this.isDetecting = false;
        this.stream = null;
        this.ws = null;
        this.fps = 0;
        this.frameCount = 0;
        this.lastTimestamp = 0;
        this.detectionTimes = [];
        
        this.backendUrl = 'http://localhost:8000'; // Change to your backend URL
        this.wsUrl = `ws://localhost:8000/ws/live`; // WebSocket URL
        
        this.init();
    }
    
    init() {
        this.startBtn.addEventListener('click', () => this.startDetection());
        this.stopBtn.addEventListener('click', () => this.stopDetection());
        this.screenshotBtn.addEventListener('click', () => this.captureScreenshot());
        
        // Initialize FPS counter
        setInterval(() => this.updateFPS(), 1000);
        
        // Test connection
        this.testConnection();
    }
    
    async testConnection() {
        try {
            const response = await fetch(`${this.backendUrl}/`);
            if (response.ok) {
                this.setConnectionStatus(true);
            } else {
                this.setConnectionStatus(false);
            }
        } catch (error) {
            this.setConnectionStatus(false);
        }
    }
    
    setConnectionStatus(connected) {
        if (connected) {
            this.connectionStatus.classList.add('connected');
            this.connectionText.textContent = 'Connected';
            this.startBtn.disabled = false;
        } else {
            this.connectionStatus.classList.remove('connected');
            this.connectionText.textContent = 'Disconnected';
            this.startBtn.disabled = true;
        }
    }
    
    async startDetection() {
        try {
            // Get webcam stream
            const constraints = {
                video: {
                    width: { ideal: 1280 },
                    height: { ideal: 720 },
                    facingMode: 'user'
                }
            };
            
            this.stream = await navigator.mediaDevices.getUserMedia(constraints);
            this.video.srcObject = this.stream;
            
            // Setup canvas
            this.overlay.width = this.video.videoWidth;
            this.overlay.height = this.video.videoHeight;
            
            // Connect WebSocket
            await this.connectWebSocket();
            
            // Start detection loop
            this.isDetecting = true;
            this.startBtn.disabled = true;
            this.stopBtn.disabled = false;
            this.status.textContent = 'Detecting...';
            this.status.style.color = '#00b894';
            
            // Start processing frames
            this.processFrame();
            
        } catch (error) {
            console.error('Error starting detection:', error);
            alert('Error accessing webcam: ' + error.message);
        }
    }
    
    async connectWebSocket() {
        try {
            this.ws = new WebSocket(this.wsUrl);
            
            this.ws.onopen = () => {
                console.log('WebSocket connected');
                this.setConnectionStatus(true);
            };
            
            this.ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                this.handleDetectionResult(data);
            };
            
            this.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
                this.setConnectionStatus(false);
            };
            
            this.ws.onclose = () => {
                console.log('WebSocket disconnected');
                this.setConnectionStatus(false);
            };
            
        } catch (error) {
            console.error('Error connecting WebSocket:', error);
        }
    }
    
    async processFrame() {
        if (!this.isDetecting) return;
        
        const startTime = performance.now();
        
        // Capture frame from video
        this.ctx.drawImage(this.video, 0, 0, this.overlay.width, this.overlay.height);
        
        // Convert canvas to base64
        const frameData = this.overlay.toDataURL('image/jpeg', 0.7);
        
        // Send via WebSocket
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                image: frameData,
                timestamp: Date.now()
            }));
        }
        
        // Calculate FPS
        this.frameCount++;
        const currentTime = performance.now();
        const deltaTime = currentTime - this.lastTimestamp;
        this.detectionTimes.push(deltaTime);
        
        if (this.detectionTimes.length > 10) {
            this.detectionTimes.shift();
        }
        
        this.lastTimestamp = currentTime;
        
        // Schedule next frame
        requestAnimationFrame(() => this.processFrame());
    }
    
    handleDetectionResult(data) {
        if (data.error) {
            console.error('Detection error:', data.error);
            return;
        }
        
        // Draw bounding boxes
        this.ctx.clearRect(0, 0, this.overlay.width, this.overlay.height);
        
        if (data.annotated_image) {
            this.drawAnnotatedImage(data.annotated_image);
        } else if (data.detections) {
            this.drawDetections(data.detections);
        }
        
        // Update statistics
        this.updateStats(data.detections);
        
        // Update detections list
        this.updateDetectionsList(data.detections);
    }
    
    drawAnnotatedImage(base64Image) {
        const img = new Image();
        img.onload = () => {
            this.ctx.drawImage(img, 0, 0, this.overlay.width, this.overlay.height);
        };
        img.src = base64Image;
    }
    
    drawDetections(detections) {
        this.ctx.strokeStyle = '#00ff88';
        this.ctx.lineWidth = 2;
        this.ctx.font = '16px Arial';
        this.ctx.fillStyle = '#00ff88';
        
        detections.forEach(detection => {
            const [x1, y1, x2, y2] = detection.bbox;
            
            // Draw bounding box
            this.ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
            
            // Draw label
            const label = `${detection.class_name} (${(detection.confidence * 100).toFixed(1)}%)`;
            this.ctx.fillStyle = 'rgba(0, 255, 136, 0.7)';
            this.ctx.fillRect(x1, y1 - 25, this.ctx.measureText(label).width + 10, 25);
            this.ctx.fillStyle = '#000';
            this.ctx.fillText(label, x1 + 5, y1 - 7);
        });
    }
    
    updateStats(detections) {
        // Update hand count
        this.handCount.textContent = detections.length;
        
        // Update average confidence
        if (detections.length > 0) {
            const avgConf = detections.reduce((sum, d) => sum + d.confidence, 0) / detections.length;
            this.avgConfidence.textContent = `${(avgConf * 100).toFixed(1)}%`;
        } else {
            this.avgConfidence.textContent = '--';
        }
        
        // Update detection FPS
        if (this.detectionTimes.length > 0) {
            const avgTime = this.detectionTimes.reduce((a, b) => a + b) / this.detectionTimes.length;
            const fps = 1000 / avgTime;
            this.detectionFps.textContent = fps.toFixed(1);
        }
    }
    
    updateDetectionsList(detections) {
        if (detections.length === 0) {
            this.detectionsList.innerHTML = `
                <div class="empty-state">
                    <i class="fas fa-hand"></i>
                    <p>No hands detected</p>
                </div>
            `;
            return;
        }
        
        let html = '';
        detections.forEach((det, index) => {
            html += `
                <div class="detection-item">
                    <div class="detection-header">
                        <strong>${det.class_name}</strong>
                        <span class="confidence">${(det.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div class="detection-info">
                        Position: (${Math.round(det.bbox[0])}, ${Math.round(det.bbox[1])})
                    </div>
                </div>
            `;
        });
        
        this.detectionsList.innerHTML = html;
    }
    
    updateFPS() {
        const currentFPS = this.frameCount;
        this.frameCount = 0;
        this.fps = currentFPS;
        this.fpsCounter.textContent = `FPS: ${currentFPS}`;
    }
    
    async captureScreenshot() {
        if (!this.isDetecting) return;
        
        // Create a canvas with current frame
        const canvas = document.createElement('canvas');
        canvas.width = this.video.videoWidth;
        canvas.height = this.video.videoHeight;
        const ctx = canvas.getContext('2d');
        
        // Draw video frame
        ctx.drawImage(this.video, 0, 0, canvas.width, canvas.height);
        
        // Draw overlay
        ctx.drawImage(this.overlay, 0, 0);
        
        // Convert to data URL
        const dataUrl = canvas.toDataURL('image/jpeg');
        
        // Add to history
        this.addToHistory(dataUrl);
        
        // Send to backend for processing (optional)
        try {
            const blob = await this.dataURLtoBlob(dataUrl);
            const formData = new FormData();
            formData.append('file', blob, 'screenshot.jpg');
            
            const response = await fetch(`${this.backendUrl}/detect/image`, {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            console.log('Screenshot processed:', result);
            
        } catch (error) {
            console.error('Error sending screenshot:', error);
        }
    }
    
    addToHistory(dataUrl) {
        const historyItem = document.createElement('div');
        historyItem.className = 'history-item';
        
        const timestamp = new Date().toLocaleTimeString();
        
        historyItem.innerHTML = `
            <img src="${dataUrl}" alt="Captured frame">
            <div class="info">
                <div>${timestamp}</div>
                <div>${this.handCount.textContent} hands</div>
            </div>
        `;
        
        this.historyGrid.insertBefore(historyItem, this.historyGrid.firstChild);
        
        // Limit history to 12 items
        if (this.historyGrid.children.length > 12) {
            this.historyGrid.removeChild(this.historyGrid.lastChild);
        }
    }
    
    dataURLtoBlob(dataUrl) {
        const arr = dataUrl.split(',');
        const mime = arr[0].match(/:(.*?);/)[1];
        const bstr = atob(arr[1]);
        let n = bstr.length;
        const u8arr = new Uint8Array(n);
        while (n--) {
            u8arr[n] = bstr.charCodeAt(n);
        }
        return new Blob([u8arr], { type: mime });
    }
    
    stopDetection() {
        this.isDetecting = false;
        this.startBtn.disabled = false;
        this.stopBtn.disabled = true;
        this.status.textContent = 'Stopped';
        this.status.style.color = '#ff7675';
        
        // Stop webcam stream
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.video.srcObject = null;
        }
        
        // Close WebSocket
        if (this.ws) {
            this.ws.close();
        }
        
        // Clear overlay
        this.ctx.clearRect(0, 0, this.overlay.width, this.overlay.height);
    }
}

// Initialize when page loads
document.addEventListener('DOMContentLoaded', () => {
    new HandGestureDetector();
});