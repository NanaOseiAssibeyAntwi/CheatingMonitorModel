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
│   └── settings.py              # Configuration
├── api/index.py                 # Vercel serverless entrypoint
├── tests/                       # Unit tests
├── dataset/                     # Sample datasets
├── debug_frames/                # Debug frame storage
├── postman/                     # API testing collection
├── requirements.txt             # Production dependencies
├── requirements-dev.txt         # Development dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip or conda

### Installation & Setup

```bash
# Navigate to project directory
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

# Install dependencies
pip install -r requirements.txt
```

### Running the API

```bash
# Basic run (development)
uvicorn cheating_detector.api.app:app --reload

# With custom host and port
uvicorn cheating_detector.api.app:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn cheating_detector.api.app:app --host 0.0.0.0 --port 8000 --workers 4
```

**Access the API:**
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

### Running Webcam Face Detection

```bash
# Real-time face detection (press Q to quit)
python faceDetector.py

# With data collection mode
python faceDetector.py --collect
```

## 🔧 API Endpoints

### Health & Status
```bash
GET /health
```

### Frame Analysis
```bash
POST /analyze/frame
Content-Type: multipart/form-data
- frame: Image file
- session_id: Session identifier
```

### Video Chunk Processing
```bash
POST /analyze/video-chunk
Content-Type: multipart/form-data
- video: Video file chunk
- session_id: Session identifier
```

### Sessions
```bash
POST /api/v1/sessions                           # Create session
DELETE /api/v1/sessions/{session_id}            # Delete session
POST /api/v1/sessions/{session_id}/reset        # Reset session
```

### Analysis
```bash
POST /api/v1/analyze/image                      # Analyze image
POST /api/v1/analyze/video                      # Analyze video
POST /api/v1/analyze/video/summary              # Video summary
POST /api/v1/analyze/landmarks                  # Analyze landmarks
POST /api/v1/score                              # Score features
```

### Datasets
```bash
GET /api/v1/datasets                            # List datasets
GET /api/v1/datasets/{filename}                 # Download dataset
```

## 🧪 Testing

### Run Tests
```bash
# Using unittest
python -m unittest discover -s tests -v

# Or with pytest
pytest tests/ -v
```

### Postman Testing

Import these files into Postman:
- `postman/CheatingDetector.postman_collection.json`
- `postman/CheatingDetector.local.postman_environment.json`

**Recommended order:**
1. Health
2. Create Session
3. Analyze Image
4. Analyze Video
5. Delete Session

**Notes:**
- Start API with `uvicorn cheating_detector.api.app:app --reload`
- Create Session automatically stores `sessionId`
- For image/video analysis, manually choose files in Postman form-data
- `Analyze Video` supports `include_landmarks=true|false`
- `Analyze Video` supports `inference_max_width` (default 640)
- Normalizes frames using video rotation metadata

## 🐳 Docker

```bash
# Build image
docker build -t cheating-detector:latest .

# Run container
docker run -p 8000:8000 cheating-detector:latest
```

## 🚢 Deployment

### Render
```bash
render deploy
# Uses render.yaml configuration
```

### Vercel (Serverless)
```bash
npm i -g vercel
vercel deploy
# Uses api/index.py as entrypoint
```

## 📊 Configuration

### Environment Variables
```bash
API_HOST=0.0.0.0
API_PORT=8000
MODEL_CONFIDENCE_THRESHOLD=0.5
SUSPICION_THRESHOLD=0.6
LOG_LEVEL=INFO
```

### Installation with Dev Dependencies
```bash
pip install -r requirements-dev.txt
```

## 📚 Key Modules

- **`cheating_detector.core.face_mesh_renderer`**: Renders facial landmarks and overlays
- **`cheating_detector.core.feature_extractor`**: Extracts behavioral features
- **`cheating_detector.core.suspicion_scorer`**: Computes suspicion scores
- **`cheating_detector.services`**: High-level orchestration

## 🔄 Integration

Used by **ChetectWebsocket** for real-time analysis:
```
myApp (client)
  ↓ (WebSocket)
ChetectWebsocket (gateway, port 8001)
  ↓ (HTTP multipart)
CheatingDetector (API, port 8000)
```

## 📝 License

[Add your license information here]

## 👥 Contributors

Developed as part of the Chetect final year project at KNUST

## 🔗 Related Projects

- **myApp**: React Native mobile application
- **ChetectWebsocket**: Real-time WebSocket gateway
- **Chetect**: Main project documentation

## Example Requests

Create a session:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/sessions
```

Analyze an uploaded image:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze/image \
  -F "image=@frame.jpg" \
  -F "session_id=YOUR_SESSION_ID"
```

Analyze an uploaded video:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze/video \
  -F "video=@sample.mp4" \
  -F "session_id=YOUR_SESSION_ID" \
  -F "sample_every_n_frames=3" \
  -F "max_frames=20" \
  -F "include_landmarks=false" \
  -F "inference_max_width=640" \
  -F "include_frame_results=false" \
  -F "max_alerts=3" \
  -F "camera_mirrored=false" \
  -F "force_rotate=none" \
  -F "save_debug_frame=true"
```

Analyze a video summary:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze/video/summary \
  -F "video=@sample.mp4" \
  -F "session_id=YOUR_SESSION_ID" \
  -F "sample_every_n_frames=3" \
  -F "max_frames=20" \
  -F "inference_max_width=640" \
  -F "max_alerts=3" \
  -F "max_key_frames=5"
```

Video response highlights:

- `frame_results`: one entry per sampled frame
- `frame_results[].observations`: human-readable notes tied to the specific signals detected in each frame
- `frame_results[].signals`: machine-readable detections (head pose, gaze, no-face, low-light, etc.) for frontend rendering/logging
- `frame_results[].sample_window_seconds`: estimated duration represented by that sampled frame
- `frame_results[].timestamp_source`: `video_fps` or `estimated_30fps` when source FPS metadata is missing
- `frame_results[].landmarks`: the detected landmark points for that sampled frame when `include_landmarks=true`
- `events`: grouped suspicious intervals across the video
- `events[].reason`: the main reason the interval was flagged
- `events[].start_timestamp_seconds`, `events[].end_timestamp_seconds`, and `events[].duration_seconds`: when and for how long that interval happened
- `alerts`: compact incident list (best for mobile/real-time feeds) with start/end/duration + reason (typically 1-3 alerts depending on activity in the chunk)
- `events[].signal_code`: machine-readable primary reason code

Video summary response highlights:

- `events`: grouped suspicious intervals only
- `alerts`: compact incident list only (few messages per chunk)
- `key_frames`: the most important sampled frames ranked by score
- no `frame_results` payload, so it is lighter for Postman and frontend consumption

Image and landmark response highlights:

- `observations`: human-readable notes generated from the detected signals
- `signals`: machine-readable detections that can be rendered directly in your mobile UI

Score already-extracted features:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/score \
  -H "Content-Type: application/json" \
  -d "{\"face_count\":1,\"features\":{\"gaze_x\":0.1,\"gaze_y\":0.0,\"blink_rate\":12.0,\"head_yaw\":3.0,\"head_pitch\":1.0,\"head_roll\":0.5,\"ear\":0.24}}"
```

## Vercel Deployment

1. Import the project into Vercel.
2. Vercel will use `api/index.py` as the Python function entrypoint.
3. The rewrite in `vercel.json` sends all routes to the FastAPI app.
4. `requirements.txt` contains the runtime dependencies needed for deployment.
5. Set `ALLOWED_ORIGINS` in Vercel if you want to lock CORS down to specific frontend domains.

## Render Deployment

This repo includes a `render.yaml` Blueprint config for a Python web service.

1. In Render, create a new Blueprint and point it to this repository.
2. Render will read `render.yaml` and use:
   - build command: `pip install -r requirements.txt`
   - start command: `uvicorn cheating_detector.api.app:app --host 0.0.0.0 --port $PORT`
   - health check path: `/health`
3. Set `ALLOWED_ORIGINS` in Render to your frontend domain(s) when moving to production.
4. The repo includes `.python-version` pinned to `3.11.9` so dependency builds stay compatible with `numpy==1.26.4` and `mediapipe==0.10.21`.

Manual service setup in Render uses the same build/start commands if you prefer not to use Blueprint.
If you already created a manual Render web service before this file existed, set `PYTHON_VERSION=3.11.9` in that service's Environment settings and redeploy.

## Notes

- `session_id` is optional but recommended when you send multiple frames from the same client, because blink rate and rolling suspicion score are temporal features.
- For repeated short video chunks (for example every 2-5 seconds), always reuse the same `session_id` so calibration and temporal features remain stable and false positives drop.
- Sessions are stored in-memory; restarting or re-scaling the service resets active sessions.
- Dataset download endpoints are read-only. Writing persistent training data is better handled with external storage on Vercel because the function filesystem is ephemeral.
- Render filesystem is also ephemeral unless you attach persistent disk/storage.
- Video uploads are supported, but shorter clips are best, especially on Vercel where serverless execution time is limited.
- The existing webcam runner still works through `faceDetector.py`.
