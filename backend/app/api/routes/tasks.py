import fastapi
from fastapi import APIRouter, File, Form, UploadFile

from app.schemas.task import BatchTask
from app.tasks import task_manager

router = APIRouter(tags=["tasks"])


@router.post("/api/tasks/batch", status_code=202)
async def create_batch(
    images: list[UploadFile] = File(...),
    detector: str = Form("yolov8n"),
):
    if not images:
        raise fastapi.HTTPException(400, "未上传图片")
    payload = [(await img.read(), img.filename or "img.jpg") for img in images]
    task = task_manager.create(payload, detector=detector)
    return task


@router.get("/api/tasks/{task_id}", response_model=BatchTask)
def get_task(task_id: str):
    task = task_manager.get(task_id)
    if task is None:
        raise fastapi.HTTPException(404, "任务不存在")
    return task