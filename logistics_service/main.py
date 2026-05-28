from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import math
import uvicorn

app = FastAPI(title="Smart Waste Logistics API")

DEPOT = {"name": "Автопарк", "x": 0, "y": 0}
BINS_DB = {
    1: {"type": "plastic", "address": "Вул. Центральна, 15", "x": 2, "y": 5},
    2: {"type": "paper", "address": "Вул. Шкільна, 8", "x": 8, "y": 1},
    3: {"type": "glass", "address": "Парк Шевченка", "x": 3, "y": 8},
    4: {"type": "metal", "address": "Промзона", "x": 9, "y": 9},
    99: {"type": "mixed", "address": "Невідома локація", "x": 5, "y": 5}
}


class RouteRequest(BaseModel):
    full_bins: list[int]


def calculate_distance(p1, p2):
    return math.sqrt((p2["x"] - p1["x"]) ** 2 + (p2["y"] - p1["y"]) ** 2)


@app.post("/generate-route")
async def generate_optimal_route(request: RouteRequest):
    if not request.full_bins:
        raise HTTPException(status_code=400, detail="Список порожній")

    target_bins = [dict(BINS_DB[b], id=b) for b in request.full_bins if b in BINS_DB]

    if not target_bins:
        return {"message": "Баки не знайдені"}

    current = DEPOT
    route = ["Автопарк"]
    unvisited = target_bins.copy()

    while unvisited:
        nearest = min(unvisited, key=lambda b: calculate_distance(current, b))
        route.append(f"Бак #{nearest['id']} ({nearest['address']})")
        current = nearest
        unvisited.remove(nearest)

    route.append("Автопарк")

    types = set(b["type"] for b in target_bins)
    truck = f"Спецмашина ({list(types)[0]})" if len(types) == 1 else "Універсальний сміттєвоз"

    return {
        "assigned_truck": truck,
        "route_steps": route,
        "estimated_time_minutes": 25  # Приблизний час
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8003, reload=True)