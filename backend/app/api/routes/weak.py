import io
import fastapi
from fastapi import APIRouter, File, UploadFile
from PIL import Image

from app.schemas.weak import ReviewRecord, ReviewRequest
from app.services import weak

router = APIRouter(tags=["weak"])


@router.post("/api/weak/pseudo-label")
async def pseudo_label(image: UploadFile = File(...)):
    data = await image.read()
    if not data:
        raise fastapi.HTTPException(400, "空图片")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise fastapi.HTTPException(400, "图片无法解析")
    image_id, candidates = weak.generate(img)
    return {"image_id": image_id, "candidates": [b.model_dump() for b in candidates]}


@router.post("/api/weak/review")
def review(req: ReviewRequest):
    weak.submit_review(ReviewRecord(image_id=req.image_id,
                                    decision=req.decision, boxes=req.boxes))
    return {"status": "recorded"}

@router.get("/api/weak/reviews")
def list_review_history(limit: int = 50):
    """审核审计历史（从 pseudo_review.jsonl 读，最新在前），供前端展示回灌记录。"""
    items = weak.iter_audit_log()
    if limit > 0:
        items = items[:limit]
    return {"total": len(items), "items": items}
