"""
Configuration for SAM2 lean backend.
Handles paths, model settings, and device selection.
Works in both local development and Docker environments.
"""
import os
from pathlib import Path

# ===== Environment Detection =====
# Check if running in Docker (APP_ROOT env var is set in Dockerfile)
IS_DOCKER = os.environ.get("APP_ROOT") is not None

# ===== Path Configuration =====
if IS_DOCKER:
    # Docker environment: use /opt/sam2 as root, /data for videos
    APP_ROOT = Path(os.environ.get("APP_ROOT", "/opt/sam2"))
    DATA_PATH = Path("/data")
    VIDEO_PATH = DATA_PATH / "gallery" / "episode_chopped.mp4"
else:
    # Local development: use relative paths from lean-backend/
    BACKEND_ROOT = Path(__file__).parent
    PROJECT_ROOT = BACKEND_ROOT.parent.parent
    APP_ROOT = PROJECT_ROOT
    DATA_PATH = PROJECT_ROOT / "demo" / "data"
    VIDEO_PATH = Path("episode_chopped.mp4")

# Verify video exists on startup (warning only, not fatal)
if not VIDEO_PATH.exists():
    print(f"⚠️  Warning: Video not found at {VIDEO_PATH}")
    print(f"   Make sure the video file exists before starting a session")

# ===== Model Configuration =====
# MODEL_SIZE = os.environ.get("MODEL_SIZE", "tiny")  # tiny | small | base_plus | large
MODEL_SIZE = "tiny"  # tiny | small | base_plus | large

# Checkpoint paths
CHECKPOINT_DIR = APP_ROOT /"sam2" / "checkpoints"

if MODEL_SIZE == "tiny":
    CHECKPOINT = CHECKPOINT_DIR / "sam2.1_hiera_tiny.pt"
    MODEL_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"
elif MODEL_SIZE == "small":
    CHECKPOINT = CHECKPOINT_DIR / "sam2.1_hiera_small.pt"
    MODEL_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
elif MODEL_SIZE == "large":
    CHECKPOINT = CHECKPOINT_DIR / "sam2.1_hiera_large.pt"
    MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
else:  # base_plus (default)
    CHECKPOINT = CHECKPOINT_DIR / "sam2.1_hiera_base_plus.pt"
    MODEL_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

# ===== Server Configuration =====
API_URL = "http://localhost:5000"
# FRONTEND_URL = os.environ.get("FRONTEND_URL", "http://localhost:5173")
FRONTEND_URL = "http://localhost:7262"

# ===== CORS Configuration =====
ALLOWED_ORIGINS = [
    FRONTEND_URL,
    "http://localhost:7262",  # Default frontend URL
    "http://localhost:5000",  # Allow self-origin
    "http://localhost:5173",  # Allow self-origin
]

