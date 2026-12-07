"""Logistics service: fraction-aware CVRP planning (OR-Tools when available, savings+2-opt otherwise)."""
import os

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import vrp

app = FastAPI(title="Smart Waste Logistics API")
DEFAULT_DEPOT = (float(os.getenv("DEPOT_LAT", 48.3225)), float(os.getenv("DEPOT_LON", 25.9515)))


class StopIn(BaseModel):
    id: str
    lat: float
    lon: float
    demand_m3: float
    fraction: str


class PlanRequest(BaseModel):
    stops: list[StopIn]
    depot: tuple[float, float] | None = None
    capacity_m3: float = 25.0
    solver: str = "ortools"


@app.get("/health")
def health():
    return {"status": "ok", "ortools": vrp.HAS_ORTOOLS}


@app.post("/plan")
def plan(req: PlanRequest):
    if not req.stops:
        raise HTTPException(400, "Немає контейнерів для вивезення")
    if req.solver not in vrp.SOLVERS:
        raise HTTPException(400, f"Невідомий розв'язувач {req.solver}")
    stops = [vrp.Stop(s.id, s.lat, s.lon, s.demand_m3, s.fraction) for s in req.stops]
    result = vrp.plan(req.depot or DEFAULT_DEPOT, stops, req.capacity_m3, req.solver)
    return {"depot": req.depot or DEFAULT_DEPOT, "by_fraction": result,
            "total_km": round(sum(p["km"] for p in result.values()), 2)}


@app.post("/compare")
def compare(req: PlanRequest):
    """Same stops, all available solvers – used on the dashboard to show the gain over the greedy baseline."""
    out = {}
    for name in vrp.SOLVERS:
        if name == "ortools" and not vrp.HAS_ORTOOLS:
            continue
        stops = [vrp.Stop(s.id, s.lat, s.lon, s.demand_m3, s.fraction) for s in req.stops]
        r = vrp.plan(req.depot or DEFAULT_DEPOT, stops, req.capacity_m3, name)
        out[name] = round(sum(p["km"] for p in r.values()), 2)
    return out


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8003)
