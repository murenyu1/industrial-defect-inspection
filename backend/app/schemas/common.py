from pydantic import BaseModel, Field


class BBox(BaseModel):
    """检测框 / 伪标注候选框，坐标为原图绝对像素。"""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    source: str = Field(description="yolo=检测器输出；pseudo=弱监督伪标注")