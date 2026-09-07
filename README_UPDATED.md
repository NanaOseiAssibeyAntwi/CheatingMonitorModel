# CheatingDetector API

AI-powered computer vision backend for detecting suspicious exam behavior. This project provides real-time analysis of facial features, gaze direction, head pose, and behavioral patterns to generate suspicion scores and alerts.

## 📋 Overview

The CheatingDetector is the analysis engine of the Chetect system. It uses MediaPipe for facial recognition and OpenCV for computer vision processing to extract behavioral features and compute temporal suspicion scores.

### Key Features

- 🎥 **Real-Time Face Detection**: MediaPipe-based facial landmark detection
- 👁️ **Gaze Tracking**: Eye gaze direction analysis
- 🔄 **Head Pose Estimation**: Head movement and orientation tracking
- 👀 **Blink Detection**: Eyeblink frequency and pattern analysis
- 📊 **Feature Extraction**: Real-time behavioral feature computation
- ⏱️ **Temporal Scoring**: Time-series suspicion analysis with ML-based scoring
- 📡 **REST API**: FastAPI endpoints for model inference
- 🎬 **Video Processing**: Frame and video chunk analysis
- 💾 **Data Collection**: Training data collection mode

## 📁 Project Structure

```
CheatingDetector/
├── cheating_detector/           # Main package
│   ├── api/                     # FastAPI application
│   │   ├── app.py              # Main application
│   │   └── schemas.py          # Request/response schemas
│   ├── core/                    # Core functionality
│   │   ├── face_mesh_renderer.py   # Face mesh rendering
│   │   ├── feature_extractor.py    # Feature extraction
│   │   ├── hud.py              # Heads-up display overlay
│   │   ├── data_collector.py    # Data collection utilities
│   │   └── suspicion_scorer.py  # Scoring algorithm
│   ├── services/                # Orchestration layer
│   │   ├── __init__.py
│   │   └── [service modules]
│   └── settings.py              # Configuration
├── api/
│   └── index.py                 # Vercel serverless entrypoint
├── runners/                     # Execution runners
├── tests/                       # Unit tests
├── dataset/                     # Sample datasets
├── debug_frames/                # Debug frame storage
├── postman/                     # API testing collection
├── faceDetector.py              # Standalone face detection script
├── feature_extractor.py         # Feature extraction utilities
├── pipeline.py                  # Processing pipeline
├── data_collector.py            # Data collection script
├── suspicion_scorer.py          # Scoring module
├── requirements.txt             # Production dependencies
├── requirements-dev.txt         # Development dependencies
├── render.yaml                  # Render deployment config
├── vercel.json                  # Vercel deployment config
├── Dockerfile                   # Docker image definition
└── README.md                    # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip or conda
- Virtual environment (recommended)

### Installation

```bash
# Clone/navigate to the project directory
cd CheatingDetector

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Windows CMD:
venv\Scripts\activate
# Unix/macOS:
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

### Running the API Server

```bash
# Basic run (development)
uvicorn cheating_detector.api.app:app --reload

# With custom host and port
uvicorn cheating_detector.api.app:app --reload --host 0.0.0.0 --port 8000

# Production mode (no auto-reload)
uvicorn cheating_detector.api.app:app --host 0.0.0.0 --port 8000 --workers 4
```

**Access the API:**
- Swagger UI (interactive docs): http://localhost:8000/docs
- ReDoc (API reference): http://localhost:8000/redoc
- Health check: http://localhost:8000/health
- OpenAPI schema: http://localhost:8000/openapi.json

### Running Webcam Face Detection

```bash
# Real-time face detection (press Q to quit)
python faceDetector.py

# With data collection mode
python faceDetector.py --collect

# Additional options:
python faceDetector.py --help
```

This will open an OpenCV window named `FYPGuard` showing:
- Live face detection
- Facial landmarks
- Head pose estimation
- Gaze direction
- Blink detection
- Real-time suspicion scores

## 🔧 API Endpoints

### Health & Status

```bash
GET /health
# Returns: { "status": "healthy" }

GET /docs
# Interactive Swagger documentation
```

### Frame Analysis

```bash
POST /analyze/frame
Content-Type: multipart/form-data

# Parameters:
# - frame: Image file (JPEG/PNG)
# - session_id: Session identifier

# Response: Frame analysis with detected features and scores
```

### Video Chunk Processing

```bash
POST /analyze/video-chunk
Content-Type: multipart/form-data

# Parameters:
# - video: Video file chunk (MP4/WebM)
# - session_id: Session identifier
# - chunk_index: Chunk sequence number

# Response: Chunk-level features and suspicion scores
```

### Batch Processing

```bash
POST /analyze/batch
Content-Type: application/json

# Request body:
{
  "session_id": "session-123",
  "frames": [
    { "image_data": "base64_encoded_image", "timestamp": 0 },
    { "image_data": "base64_encoded_image", "timestamp": 1000 }
  ]
}

# Response: Array of frame analyses with aggregate scoring
```

## 📊 Configuration

### Environment Variables

```bash
# API Settings
API_HOST=0.0.0.0
API_PORT=8000

# Model Settings
MODEL_CONFIDENCE_THRESHOLD=0.5
MODEL_MAX_FACES=1

# Feature Detection
ENABLE_GAZE_TRACKING=true
ENABLE_HEAD_POSE=true
ENABLE_BLINK_DETECTION=true

# Scoring
SUSPICION_THRESHOLD=0.6
TEMPORAL_WINDOW_SIZE=30  # seconds

# Logging
LOG_LEVEL=INFO
DEBUG_MODE=false
```

### Application Settings

Edit `cheating_detector/settings.py` to customize:
- Model confidence thresholds
- Feature extraction parameters
- Scoring algorithm weights
- API behavior

## 🧪 Testing

### Run All Tests

```bash
# Using unittest
python -m unittest discover -s tests -v

# Or with pytest (if installed)
pytest tests/ -v
```

### Run Specific Test Suite

```bash
python -m unittest tests.test_api -v
python -m unittest tests.test_feature_extraction -v
python -m unittest tests.test_suspicion_scorer -v
```

### Test with Sample Data

```bash
# Run data collection mode to generate test frames
python faceDetector.py --collect

# Process sample dataset
python pipeline.py --input dataset/sample.csv --output results/
```

### Integration Testing

```bash
# Test API endpoints with curl
curl http://localhost:8000/health

# Or use Postman collection
# Import: postman/CheatingDetector.postman_collection.json
# Environment: postman/CheatingDetector.local.postman_environment.json
```

## 📦 Development

### Install Development Dependencies

```bash
pip install -r requirements-dev.txt
```

### Code Quality

```bash
# Linting
pylint cheating_detector/

# Type checking
mypy cheating_detector/

# Code formatting
black cheating_detector/
isort cheating_detector/
```

### Data Collection

```bash
# Interactive data collection
python data_collector.py

# Options:
python data_collector.py --output dataset/custom.csv
python data_collector.py --frames 500  # Collect 500 frames
```

## 🐳 Docker

### Build Docker Image

```bash
docker build -t cheating-detector:latest .
```

### Run Container

```bash
docker run -p 8000:8000 \
  -e MODEL_API_BASE_URL="http://127.0.0.1:8000" \
  cheating-detector:latest
```

### Docker Compose (with other services)

```bash
docker-compose up
```

## 🚢 Deployment

### Render Deployment

```bash
# Using render.yaml
render deploy

# Or via web interface:
# 1. Connect your GitHub repository to Render
# 2. Create new Web Service
# 3. Select "Python" runtime
# 4. Deploy from render.yaml
```

### Vercel Deployment (Serverless)

```bash
# Install Vercel CLI
npm i -g vercel

# Deploy
vercel deploy

# Configure environment variables in vercel.json or Vercel dashboard
```

### Manual Server Deployment

```bash
# On your server:
git clone <repository>
cd CheatingDetector
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn cheating_detector.api.app:app --host 0.0.0.0 --port 8000
```

### Process Manager (systemd, supervisord, PM2)

```bash
# Example: systemd service file (cheating-detector.service)
[Service]
ExecStart=/path/to/venv/bin/uvicorn cheating_detector.api.app:app
WorkingDirectory=/path/to/CheatingDetector
Restart=always
```

## 📋 API Request Examples

### Analyze a Frame

```bash
curl -X POST http://localhost:8000/analyze/frame \
  -F "frame=@/path/to/image.jpg" \
  -F "session_id=session-123"
```

### Python Client Example

```python
import requests

# Analyze frame
with open('frame.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/analyze/frame',
        files={'frame': f},
        data={'session_id': 'session-123'}
    )
    analysis = response.json()
    print(f"Suspicion Score: {analysis['suspicion_score']}")
    print(f"Detected Features: {analysis['features']}")
```

### JavaScript/TypeScript Client Example

```typescript
async function analyzeFrame(frame: File, sessionId: string) {
  const formData = new FormData();
  formData.append('frame', frame);
  formData.append('session_id', sessionId);

  const response = await fetch('http://localhost:8000/analyze/frame', {
    method: 'POST',
    body: formData,
  });

  const result = await response.json();
  console.log('Analysis:', result);
}
```

## 🔄 Integration with ChetectWebsocket

The CheatingDetector API is used by ChetectWebsocket for real-time analysis:

```
myApp (client)
    ↓ (WebSocket frames)
ChetectWebsocket (gateway) 
    ↓ (HTTP multipart)
CheatingDetector (API)
    ↓ (responses)
ChetectWebsocket (gateway)
    ↓ (WebSocket alerts)
myApp (invigilator dashboard)
```

### Expected Configuration

ChetectWebsocket will call:
```
POST http://localhost:8000/analyze/frame
POST http://localhost:8000/analyze/video-chunk
```

## 📚 Key Modules

### `cheating_detector.core.face_mesh_renderer`
Renders facial landmarks and debugging overlays on video frames.

### `cheating_detector.core.feature_extractor`
Extracts behavioral features from facial data:
- Gaze vector
- Head orientation
- Blink patterns
- Eye contact duration
- Head movement velocity

### `cheating_detector.core.suspicion_scorer`
Computes suspicion scores using:
- Real-time feature analysis
- Temporal pattern matching
- Weighted scoring algorithm
- Threshold-based alerting

### `cheating_detector.services`
High-level orchestration for:
- Session management
- Frame batching
- Result aggregation
- Event generation

## 🛠️ Troubleshooting

### Port Already in Use

```bash
# Find process using port 8000
lsof -i :8000  # Unix/macOS
netstat -ano | findstr :8000  # Windows

# Kill process (replace PID with actual process ID)
kill -9 PID  # Unix/macOS
taskkill /PID <PID> /F  # Windows
```

### GPU Acceleration

```bash
# Install GPU support (CUDA for TensorFlow/MediaPipe)
pip install tensorflow[and-cuda]

# Or with Conda
conda install tensorflow-gpu
```

### Memory Issues

```bash
# Reduce batch size or frame resolution
# Edit cheating_detector/settings.py
MAX_BATCH_SIZE = 8  # Reduce from default
FRAME_WIDTH = 640   # Reduce from 1280
FRAME_HEIGHT = 480  # Reduce from 720
```

## 📖 Documentation

- **API Docs**: http://localhost:8000/docs (when running)
- **Code Documentation**: See docstrings in source files
- **Schema Definitions**: `cheating_detector/api/schemas.py`

## 📝 License

[Add your license information here]

## 👥 Contributors

Developed as part of the Chetect final year project at KNUST

## 🔗 Related Projects

- **myApp**: React Native mobile application
- **ChetectWebsocket**: Real-time WebSocket gateway
- **Chetect**: Main project documentation

## 📞 Support & Issues

For bugs, feature requests, or questions:
1. Check existing issues in the repository
2. Provide detailed reproduction steps
3. Include environment details (Python version, OS, etc.)
