import io

import fastapi
from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse

from app.services import reports_store

router = APIRouter(tags=["reports"])


@router.get("/api/reports")
def list_reports(page: int = 1, page_size: int = 20):
    items, total = reports_store.list_reports(page, page_size)
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [r.model_dump(mode="json") for r in items],
    }


@router.get("/api/reports/{report_id}")
def get_report(report_id: str):
    report = reports_store.get(report_id)
    if report is None:
        raise fastapi.HTTPException(404, "报告不存在")
    return report


@router.post("/api/reports/{report_id}/export")
def export_report(report_id: str):
    report = reports_store.get(report_id)
    if report is None:
        raise fastapi.HTTPException(404, "报告不存在")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfgen import canvas
    except ImportError:
        raise fastapi.HTTPException(501, "服务器未安装 reportlab")

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    y = height - 60
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, f"Defect Inspection Report {report.id[:8]}")
    y -= 30
    c.setFont("Helvetica", 11)
    # 中文以图片/ASCII 兜底：骨架阶段用转义，阶段 5 注册中文字体
    for line in [
        f"Severity: {report.severity.value}   VLM: {report.vlm_status.value}",
        f"Time: {report.created_at.isoformat()}",
        "",
        "Summary:",
        report.summary.encode("ascii", "replace").decode(),
        "",
        "Suggestions:",
        *[f"- {s.encode('ascii', 'replace').decode()}" for s in report.suggestions],
    ]:
        c.drawString(50, y, line[:100])
        y -= 18
    c.showPage()
    c.save()
    buf.seek(0)
    return Response(content=buf.read(), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="report_{report.id[:8]}.pdf"'})