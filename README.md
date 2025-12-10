# SAM2 Lean Backend

Minimal FastAPI-based REST backend for SAM2 video object segmentation.

## Overview

This is a streamlined backend extracted from the SAM2 demo, converted from Flask+GraphQL to FastAPI+REST. It provides a clean REST API for video object tracking and segmentation using the SAM2 model.

## Features

- **REST API**: Simple REST endpoints (no GraphQL complexity)
- **FastAPI**: Modern, fast, async-capable Python web framework
- **CUDA Support**: Auto-detects and uses NVIDIA GPUs when available
- **Streaming**: Efficient multipart streaming for mask propagation
- **Session Management**: Thread-safe session handling for multiple concurrent users

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.5.1
- CUDA toolkit (optional, for GPU acceleration)
- SAM2 package installed from main repo

## Installation

### 1. Install SAM2

From the repository root:

```bash
cd D:\work\sam2
pip install -e .
```

### 2. Download Model Checkpoints

```bash
cd checkpoints
./download_ckpts.sh  # or download_ckpts.bat on Windows
cd ..
```

### 3. Install Backend Dependencies

```bash
cd demo/lean-backend
pip install -r requirements.txt
```

### 4. Verify Video Path

Ensure the test video exists:
```bash
# Should exist: demo/data/gallery/episode_chopped.mp4
```

## Usage

### Option 1: Docker (Recommended)

The easiest way to run the lean-backend is with Docker Compose:

```bash
# From the repository root
docker compose up --build lean-backend
```

This will:
- Build the Docker image with all dependencies
- Download model checkpoints automatically
- Mount the data directory for video access
- Start the backend on `http://localhost:5000`

To run both frontend and lean-backend together:

```bash
docker compose up --build frontend lean-backend
```

Then open `http://localhost:7262` in your browser.

### Option 2: Local Development

```bash
cd demo/lean-backend
uvicorn app:app --host 0.0.0.0 --port 5000 --reload
```

The server will start on `http://localhost:5000`.

### Configuration

Environment variables:

- `MODEL_SIZE`: Model to use (`tiny`, `small`, `base_plus`, `large`). Default: `base_plus`
- `APP_ROOT`: Path to SAM2 repository root. Default: auto-detected
- `API_URL`: Backend URL. Default: `http://localhost:7263`
- `FRONTEND_URL`: Frontend URL for CORS. Default: `http://localhost:7262`
- `SAM2_DEMO_FORCE_CPU_DEVICE`: Force CPU (set to `1`). Default: auto-detect

### API Endpoints

#### 1. Create Session
```http
POST /api/session
Content-Type: application/json

{
  "video_path": "gallery/episode_chopped.mp4"
}
```

Response:
```json
{
  "session_id": "uuid-string"
}
```

#### 2. Add Points
```http
POST /api/session/{session_id}/points
Content-Type: application/json

{
  "frame_index": 0,
  "object_id": 0,
  "points": [[0.5, 0.5], [0.6, 0.6]],
  "labels": [1, 1],
  "clear_old_points": false
}
```

Points are normalized to [0, 1] range. Labels: `1` = positive (add), `0` = negative (remove).

Response:
```json
{
  "frame_index": 0,
  "masks": [
    {
      "object_id": 0,
      "rle_mask": {
        "size": [720, 1280],
        "counts": "..."
      }
    }
  ]
}
```

#### 3. Clear Points
```http
DELETE /api/session/{session_id}/frame/{frame_idx}/object/{obj_id}/points
```

Clears all points for the specified object in the given frame.

#### 4. Remove Object
```http
DELETE /api/session/{session_id}/object/{object_id}
```

Removes an object from tracking entirely.

#### 5. Propagate Masks
```http
POST /api/session/{session_id}/propagate
Content-Type: application/json

{
  "start_frame_index": 0
}
```

Streams masks for all frames as multipart response. Propagates both forward and backward from the start frame.

#### 6. Cleanup Session
```http
DELETE /api/session/{session_id}
```

Deletes the session and frees up resources.

Response:
```json
{
  "success": true
}
```

## Development

### Project Structure

```
demo/lean-backend/
├── app.py                  # FastAPI application + endpoints
├── config.py               # Configuration and paths
├── models.py               # Pydantic request/response models
├── inference/
│   ├── predictor.py        # InferenceAPI (wraps SAM2VideoPredictor)
│   ├── multipart.py        # Multipart streaming response builder
│   └── data_types.py       # Internal data types
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

### Testing Locally

1. Start backend (port 7263)
2. Start frontend (port 7262)
3. Open http://localhost:7262
4. Create session → Add points → Track → See masks

### Deployment

#### Docker Deployment (EC2 or any server with GPU)

1. Install Docker and nvidia-docker2
2. Verify GPU access: `docker run --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi`
3. Clone repository and navigate to root
4. Run with docker compose:

```bash
# Start lean-backend with GPU
docker compose up -d lean-backend

# Or start both frontend and backend
docker compose up -d frontend lean-backend
```

**Docker Configuration:**
- Uses CUDA 12.1 PyTorch base image
- Automatically downloads checkpoints on first build
- GPU access via `deploy.resources.reservations.devices`
- Volume mounts: `demo/lean-backend` and `demo/data`

#### Manual Deployment (without Docker)

For CUDA GPU deployment:

1. Use Deep Learning AMI with CUDA pre-installed
2. Verify GPU: `nvidia-smi`
3. Verify PyTorch CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
4. Run with Gunicorn:

```bash
gunicorn app:app \
  --workers 1 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:5000 \
  --timeout 300
```

**Note**: Use single worker (`--workers 1`) to avoid model loading overhead.

## Differences from Original Demo Backend

- **Framework**: FastAPI instead of Flask
- **API**: REST instead of GraphQL
- **Simplicity**: No video upload/transcoding (hardcoded video path)
- **Session cleanup**: Explicit DELETE endpoint
- **Dependencies**: Minimal (no Strawberry, no Relay compiler)

## Troubleshooting

### "Video not found" error
Ensure `demo/data/gallery/episode_chopped.mp4` exists.

### CUDA not detected
- Check: `nvidia-smi` shows GPU
- Check: `python -c "import torch; print(torch.cuda.is_available())"` returns `True`
- Force CPU: `export SAM2_DEMO_FORCE_CPU_DEVICE=1`

### Import errors
Make sure SAM2 is installed: `pip install -e .` from repo root.

### Port already in use
Change port: `uvicorn app:app --port 8000`

## License

Same as SAM2: Apache 2.0

## Future Enhancements

- [ ] S3 video loading (download from S3 URI)
- [ ] Video upload support
- [ ] Multiple concurrent sessions per user
- [ ] WebSocket for real-time updates
- [ ] Docker containerization
