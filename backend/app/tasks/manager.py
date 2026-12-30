"""进程内任务队列（dev 用）；Celery 实现保持 create/get 同名接口即可替换。"""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

from app.schemas.task import BatchTask, TaskStatus
from app.services.pipeline import run_pipeline

logger = logging.getLogger(__name__)


class TaskManager:
    def __init__(self, max_workers: int = 2):
        self._tasks: dict[str, BatchTask] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    def create(self, images: list[tuple[bytes, str]], detector: str) -> BatchTask:
        task = BatchTask(total=len(images))
        with self._lock:
            self._tasks[task.task_id] = task
        self._pool.submit(self._run, task.task_id, images, detector)
        logger.info("批量任务已创建 task=%s 数量=%d", task.task_id, len(images))
        return task

    def _run(self, task_id: str, images: list[tuple[bytes, str]], detector: str) -> None:
        task = self._tasks[task_id]
        task.status = TaskStatus.RUNNING
        try:
            for i, (data, name) in enumerate(images):
                try:
                    # 批量任务默认不调 VLM，节省 API 额度
                    result = run_pipeline(data, name, detector=detector,
                                          enable_anomaly=True, enable_vlm=False)
                    task.results.append(result)
                except Exception:
                    logger.exception("批量任务中第 %d 张处理失败: %s", i, name)
                task.finished = i + 1
                task.progress = round((i + 1) / max(len(images), 1), 3)
            task.status = TaskStatus.SUCCEEDED
        except Exception:
            logger.exception("批量任务失败 task=%s", task_id)
            task.status = TaskStatus.FAILED

    def get(self, task_id: str) -> BatchTask | None:
        with self._lock:
            return self._tasks.get(task_id)


task_manager = TaskManager()