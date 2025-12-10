"""
SAM2 Lean Backend - FastAPI REST API
Minimal backend for SAM2 video annotation with REST endpoints.
"""
import logging
from typing import Generator
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse

import config
from models import (
    SessionCreateRequest,
    SessionResponse,
    AddPointsRequest,
    FrameMasksResponse,
    PropagateRequest,
    SuccessResponse,
    MaskOnObject,
    RLEMask,
)
from inference.predictor import InferenceAPI
from inference.data_types import (
    StartSessionRequest,
    AddPointsRequest as InferenceAddPointsRequest,
    ClearPointsInFrameRequest,
    RemoveObjectRequest,
    CloseSessionRequest,
    PropagateInVideoRequest,
)
from inference.multipart import MultipartResponseBuilder

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="SAM2 Lean Backend",
    description="Minimal REST API for SAM2 video object segmentation",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize inference API (singleton)
inference_api = InferenceAPI()


# ===== Health Check =====
@app.get("/healthy")
def health_check():
    """Health check endpoint."""
    return {"status": "OK"}


# ===== REST Endpoints =====

@app.post("/api/session", response_model=SessionResponse)
def create_session(request: SessionCreateRequest):
    """
    Create a new SAM2 tracking session.
    Initializes the model with the specified video.
    """
    try:
        logger.info(f"Creating session for video: {request.video_path}")

        # Convert to hardcoded video path
        inference_request = StartSessionRequest(type="start_session", path=str(config.VIDEO_PATH))
        response = inference_api.start_session(inference_request)

        logger.info(f"Session created: {response.session_id}")
        return SessionResponse(session_id=response.session_id)

    except Exception as e:
        logger.error(f"Failed to create session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/session/{session_id}/points", response_model=FrameMasksResponse)
def add_points(session_id: str, request: AddPointsRequest):
    """
    Add point prompts to a specific object in a frame.
    Returns masks for the current frame.
    """
    try:
        logger.info(
            f"Adding points for session {session_id}, "
            f"frame {request.frame_index}, object {request.object_id}"
            f"points {request.points}, labels {request.labels}, clear_old_points {request.clear_old_points}"
        )

        # Convert to inference request
        inference_request = InferenceAddPointsRequest(
            type="add_points",
            session_id=session_id,
            frame_index=request.frame_index,
            object_id=request.object_id,
            points=request.points,
            labels=request.labels,
            clear_old_points=request.clear_old_points,
        )
        print(f"inference_request: {inference_request}")

        response = inference_api.add_points(inference_request)
        print(f"response: {response}")
        # Convert response to REST format
        masks = [
            MaskOnObject(
                object_id=mask.object_id,
                rle_mask=RLEMask(
                    size=mask.mask.size,
                    counts=mask.mask.counts,
                ),
            )
            for mask in response.results
        ]

        return FrameMasksResponse(
            frame_index=response.frame_index,
            masks=masks,
        )

    except Exception as e:
        logger.error(f"Failed to add points: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/session/{session_id}/frame/{frame_idx}/object/{obj_id}/points")
def clear_points(session_id: str, frame_idx: int, obj_id: int):
    """
    Clear all points for a specific object in a frame.
    Returns updated masks for the frame.
    """
    try:
        logger.info(
            f"Clearing points for session {session_id}, "
            f"frame {frame_idx}, object {obj_id}"
        )

        inference_request = ClearPointsInFrameRequest(
            session_id=session_id,
            frame_index=frame_idx,
            object_id=obj_id,
        )

        response = inference_api.clear_points_in_frame(inference_request)

        # Convert response to REST format
        masks = [
            MaskOnObject(
                object_id=mask.object_id,
                rle_mask=RLEMask(
                    size=mask.mask.size,
                    counts=mask.mask.counts,
                ),
            )
            for mask in response.data
        ]

        return FrameMasksResponse(
            frame_index=response.frame_index,
            masks=masks,
        )

    except Exception as e:
        logger.error(f"Failed to clear points: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/session/{session_id}/object/{object_id}")
def remove_object(session_id: str, object_id: int):
    """
    Remove an object from tracking.
    Returns success status.
    """
    try:
        logger.info(f"Removing object {object_id} from session {session_id}")

        inference_request = RemoveObjectRequest(
            session_id=session_id,
            object_id=object_id,
        )

        response = inference_api.remove_object(inference_request)

        return SuccessResponse(success=True)

    except Exception as e:
        logger.error(f"Failed to remove object: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/session/{session_id}/propagate")
async def propagate(session_id: str, request: PropagateRequest):
    """
    Propagate masks across all frames in the video.
    Streams results as multipart response.
    """
    try:
        logger.info(
            f"Starting propagation for session {session_id}, "
            f"start frame {request.start_frame_index}"
        )

        # Create streaming generator
        def stream_masks() -> Generator[bytes, None, None]:
            """Generator that yields multipart chunks."""
            boundary = "frame"

            inference_request = PropagateInVideoRequest(
                type="propagate_in_video",
                session_id=session_id,
                start_frame_index=request.start_frame_index,
            )

            with inference_api.autocast_context():
                for chunk in inference_api.propagate_in_video(request=inference_request):
                    yield MultipartResponseBuilder.build(
                        boundary=boundary,
                        headers={
                            "Content-Type": "application/json; charset=utf-8",
                            "Frame-Current": "-1",
                            "Frame-Total": "-1",
                            "Mask-Type": "RLE[]",
                        },
                        body=chunk.to_json().encode("UTF-8"),
                    ).get_message()

        return StreamingResponse(
            stream_masks(),
            media_type="multipart/x-savi-stream; boundary=frame",
        )

    except Exception as e:
        logger.error(f"Failed to propagate: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/session/{session_id}", response_model=SuccessResponse)
def cleanup_session(session_id: str):
    """
    Cleanup and remove a session.
    Frees up memory and resources.
    """
    try:
        logger.info(f"Cleaning up session {session_id}")

        inference_request = CloseSessionRequest(session_id=session_id)
        response = inference_api.close_session(inference_request)

        return SuccessResponse(success=response.success)

    except Exception as e:
        logger.error(f"Failed to cleanup session: {e}")
        raise HTTPException(status_code=500, detail=str(e))





if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=5000,
        reload=True,
    )
