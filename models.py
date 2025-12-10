"""
Pydantic models for REST API request/response validation.
These mirror the GraphQL types but use Pydantic's BaseModel.
"""
from pydantic import BaseModel
from typing import List, Optional


# Request Models
class SessionCreateRequest(BaseModel):
    video_path: str = "gallery/episode_chopped.mp4"  # Hardcoded default


class AddPointsRequest(BaseModel):
    frame_index: int
    object_id: int
    points: List[List[float]]  # [[x, y], ...] normalized to [0, 1]
    labels: List[int]  # [1 for positive, 0 for negative, ...]
    clear_old_points: bool = False


class PropagateRequest(BaseModel):
    start_frame_index: int = 0


# Response Models
class RLEMask(BaseModel):
    size: List[int]  # [height, width]
    counts: str


class MaskOnObject(BaseModel):
    object_id: int
    rle_mask: RLEMask


class FrameMasksResponse(BaseModel):
    frame_index: int
    masks: List[MaskOnObject]


class SessionResponse(BaseModel):
    session_id: str


class SuccessResponse(BaseModel):
    success: bool
