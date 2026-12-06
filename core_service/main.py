"""Core service: registry of container sites, sensor state, CV events and route plans; serves the dashboard."""
import json
import os
from datetime import datetime, timedelta

import requests
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

import models
import mqtt
import schemas
from database import SessionLocal, engine, get_db

LOGISTICS_URL = os.getenv("LOGISTICS_URL", "http://127.0.0.1:8003")
SITES_FILE = os.getenv("SITES_FILE", os.path.join(os.path.dirname(__file__), "..", "data", "sites.json"))
FRONTEND_DIR = os.getenv("FRONTEND_DIR", os.path.join(os.path.dirname(__file__), "..", "frontend"))

models.Base.metadata.create_all(bind=engine)
app = FastAPI(title="Smart Waste Core API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def seed():
    db = SessionLocal()
    try:
        if db.query(models.Site).count() or not os.path.exists(SITES_FILE):
            return
        data = json.load(open(SITES_FILE, encoding="utf-8"))
        for s in data["sites"]:
            db.add(models.Site(id=s["id"], name=s["name"], lat=s["lat"], lon=s["lon"], camera=s.get("camera", True)))
            for c in s["containers"]:
                db.add(models.Container(id=c["id"], site_id=s["id"], fraction=c["fraction"],
                                        volume_m3=c["volume_m3"], fill_level=c.get("initial_fill", 0.0),
                                        fill_rate=c.get("rate_per_h", 0.0)))
        db.commit()
        print(f"🌱 Завантажено {len(data['sites'])} майданчиків з {SITES_FILE}")
    finally:
        db.close()


def on_reading(container_id: str, level: float, ts: datetime):
    db = SessionLocal()
    try:
        c = db.get(models.Container, container_id)
        if c is None:
            return
        dt_h = (ts - c.updated_at).total_seconds() / 3600 if c.updated_at else 0
        if 0 < dt_h < 48 and level > c.fill_level:  # exponential smoothing of the fill rate
            c.fill_rate = 0.8 * c.fill_rate + 0.2 * (level - c.fill_level) / dt_h
        c.fill_level, c.updated_at = level, ts
        db.add(models.FillHistory(container_id=container_id, fill_level=level, timestamp=ts))
        db.commit()
        if level >= 0.95:
            mqtt.send_alert(c.site_id, f"Контейнер {c.id} ({c.fraction}) заповнений на {level:.0%}", fill_level=level)
    finally:
        db.close()


seed()
mqtt.connect_mqtt(on_reading)


@app.get("/")
def root():
    return RedirectResponse("/ui/")


@app.get("/api/sites")
def sites(db: Session = Depends(get_db)):
    out = []
    since = datetime.utcnow() - timedelta(hours=24)
    for s in db.query(models.Site).all():
        open_events = [e for e in s.events if e.status in ("new", "confirmed") and e.created_at >= since]
        out.append({
            "id": s.id, "name": s.name, "lat": s.lat, "lon": s.lon, "camera": s.camera,
            "containers": [{"id": c.id, "fraction": c.fraction, "fill_level": round(c.fill_level, 3),
                            "fill_rate": round(c.fill_rate, 4), "updated_at": c.updated_at} for c in s.containers],
            "open_events": [{"id": e.id, "type": e.type, "fraction": e.fraction} for e in open_events],
        })
    return out


@app.get("/api/events")
def events(limit: int = 50, db: Session = Depends(get_db)):
    q = db.query(models.Event).order_by(models.Event.created_at.desc()).limit(limit)
    return [{"id": e.id, "site_id": e.site_id, "type": e.type, "fraction": e.fraction,
             "confidence": e.confidence, "support": e.support, "n_frames": e.n_frames,
             "status": e.status, "created_at": e.created_at, "details": e.details} for e in q]


@app.post("/api/events")
def create_event(ev: schemas.EventIn, db: Session = Depends(get_db)):
    if db.get(models.Site, ev.site_id) is None:
        raise HTTPException(404, "Невідомий майданчик")
    e = models.Event(**ev.model_dump())
    if ev.type == "uncertain":
        e.status = "new"  # abstention: an operator has to confirm
    db.add(e)
    db.commit()
    db.refresh(e)
    label = {"contamination": "засмічення контейнера", "litter": "сміття поза контейнерами",
             "overflow": "переповнення", "uncertain": "потрібна перевірка оператором"}.get(ev.type, ev.type)
    mqtt.send_alert(ev.site_id, f"Майданчик {ev.site_id}: {label}" + (f" ({ev.fraction})" if ev.fraction else ""),
                    event_id=e.id)
    return {"id": e.id}


@app.patch("/api/events/{event_id}")
def patch_event(event_id: int, p: schemas.EventPatch, db: Session = Depends(get_db)):
    e = db.get(models.Event, event_id)
    if e is None:
        raise HTTPException(404)
    if p.status not in ("confirmed", "rejected", "resolved"):
        raise HTTPException(400, "status: confirmed | rejected | resolved")
    e.status = p.status
    db.commit()
    return {"id": e.id, "status": e.status}


def select_stops(db: Session, p: schemas.PlanIn):
    """Formula 2.12: forecast fill >= theta, or an open CV event; once a fraction is dispatched,
    containers of that fraction above theta_low are added opportunistically."""
    flagged = {(e.site_id, e.fraction) for e in db.query(models.Event)
               .filter(models.Event.status.in_(["new", "confirmed"]), models.Event.type != "uncertain")}
    cs = db.query(models.Container).all()
    trigger = set()
    for c in cs:
        forecast = c.fill_level + c.fill_rate * p.horizon_h
        if forecast >= p.theta or (c.site_id, c.fraction) in flagged or (c.site_id, None) in flagged:
            trigger.add(c.fraction)
    stops = []
    for c in cs:
        hit = (c.site_id, c.fraction) in flagged or (c.site_id, None) in flagged
        if c.fraction in trigger and (c.fill_level >= p.theta_low or hit):
            s = c.site
            stops.append({"id": c.id, "lat": s.lat, "lon": s.lon, "fraction": c.fraction,
                          "demand_m3": round(max(c.fill_level, 0.1) * c.volume_m3, 3)})
    return stops


@app.post("/api/routes/plan")
def plan_routes(p: schemas.PlanIn, db: Session = Depends(get_db)):
    stops = select_stops(db, p)
    if not stops:
        return {"message": "Немає контейнерів, що потребують вивезення", "by_fraction": {}}
    try:
        r = requests.post(f"{LOGISTICS_URL}/plan", json={"stops": stops, "solver": p.solver,
                                                          "capacity_m3": p.capacity_m3}, timeout=30)
        r.raise_for_status()
    except Exception as e:
        raise HTTPException(502, f"Сервіс логістики недоступний: {e}")
    plan = r.json()
    rp = models.RoutePlan(solver=p.solver, total_km=plan["total_km"], plan=plan)
    db.add(rp)
    db.commit()
    return {"id": rp.id, **plan}


@app.get("/api/routes/latest")
def latest_route(db: Session = Depends(get_db)):
    rp = db.query(models.RoutePlan).order_by(models.RoutePlan.id.desc()).first()
    return {"id": rp.id, "created_at": rp.created_at, **rp.plan} if rp else {}


@app.post("/api/routes/{plan_id}/execute")
def execute(plan_id: int, db: Session = Depends(get_db)):
    """Mark every container of the plan as emptied (in the demo the truck 'drives' instantly)."""
    rp = db.get(models.RoutePlan, plan_id)
    if rp is None:
        raise HTTPException(404)
    ids = [cid for f in rp.plan["by_fraction"].values() for t in f["trips"] for cid in t]
    for cid in ids:
        c = db.get(models.Container, cid)
        c.fill_level = 0.0
        c.updated_at = datetime.utcnow()
        for e in db.query(models.Event).filter(models.Event.site_id == c.site_id,
                                                models.Event.status.in_(["new", "confirmed"])):
            if e.fraction in (None, c.fraction):
                e.status = "resolved"
    db.commit()
    mqtt.publish(mqtt.COLLECTED_TOPIC, {"containers": ids})
    return {"emptied": len(ids)}


if os.path.isdir(FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=FRONTEND_DIR, html=True), name="ui")
