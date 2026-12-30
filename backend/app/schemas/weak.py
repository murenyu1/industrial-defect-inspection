from enum import Enum

from pydantic import BaseModel

from app.schemas.common import BBox


class ReviewDecision(str, Enum):
    APPROVED = "approved"
    MODIFIED = "modified"
    REJECTED = "rejected"


class ReviewRequest(BaseModel):
    image_id: str
    decision: ReviewDecision
    boxes: list[BBox] = []


class ReviewRecord(BaseModel):
    image_id: str
    decision: ReviewDecision
    boxes: list[BBox] = []