"""报告内存存储（骨架阶段）；阶段 5 替换为 SQLite/SQLAlchemy。"""
import threading

from app.schemas.report import Report

_reports: dict[str, Report] = {}
_lock = threading.Lock()


def save(report: Report) -> None:
    with _lock:
        _reports[report.id] = report


def get(report_id: str) -> Report | None:
    with _lock:
        return _reports.get(report_id)


def list_reports(page: int = 1, page_size: int = 20) -> tuple[list[Report], int]:
    with _lock:
        items = sorted(_reports.values(), key=lambda r: r.created_at, reverse=True)
    total = len(items)
    start = max(page - 1, 0) * page_size
    return items[start:start + page_size], total