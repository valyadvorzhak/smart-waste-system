from typing import Optional

from pydantic import BaseModel


class EventIn(BaseModel):
    site_id: str
    type: str
    fraction: Optional[str] = None
    confidence: float = 0.0
    support: float = 0.0
    n_frames: int = 0
    details: dict = {}


class EventPatch(BaseModel):
    status: str


class PlanIn(BaseModel):
    theta: float = 0.85
    theta_low: float = 0.5
    horizon_h: float = 12.0
    solver: str = "ortools"
    capacity_m3: float = 25.0
