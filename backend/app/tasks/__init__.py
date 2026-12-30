"""批量任务队列。

骨架阶段使用进程内 ThreadPoolExecutor（无需 Redis，前端可直接联调）；
集成阶段替换为 Celery + Redis（AGENTS.md §5），TaskManager 接口保持不变。
"""
from app.tasks.manager import task_manager

__all__ = ["task_manager"]