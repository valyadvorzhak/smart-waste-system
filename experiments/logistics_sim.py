"""Simulation experiment: collection policies x routing solvers on the digital twin.

Policies (all plan at 06:00 every day, routes are built separately per fraction):
  fixed       – fixed schedule (mixed daily, plastic every 2 days, paper every 3, glass weekly);
  sensor      – containers whose forecast fill by the next morning exceeds THETA;
  sensor+cv   – as 'sensor', plus overflow events from site cameras (event-level recall/precision
                of the CV module) that catch containers with failed sensors.
Metrics: km driven, stops, container-hours in overflow, mean fill at pickup.

Usage: python3 logistics_sim.py [--days 28] [--seeds 10] [--solvers nearest_neighbor,savings,ortools]
"""
import argparse
import json
import os
import random
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sensor_emulator"))
sys.path.insert(0, os.path.join(ROOT, "logistics_service"))
from twin import DEPOT, make_city  # noqa: E402
import vrp  # noqa: E402

SCHEDULE = {"other": 1, "plastic": 2, "paper": 3, "glass": 7}
THETA = 0.9       # trigger: forecast fill by next morning
THETA_LOW = 0.3   # opportunistic pickup of the same fraction once a truck is dispatched
CAPACITY = 25.0  # m3 of loose waste per trip


def run(policy, solver, seed, days=28, warmup=3, sensor_failure=0.1, ev_recall=0.7, ev_fp_rate=0.02,
        schedule=None, theta=THETA, theta_low=THETA_LOW):
    schedule = schedule or SCHEDULE
    city = make_city(seed=seed, sensor_failure=sensor_failure)
    rng = random.Random(seed + 1000)
    hist = {c.id: [] for c in city.containers}  # sensor readings at 06:00
    cv_flag = set()
    tot = {"km": 0.0, "stops": 0, "trips": 0, "fill_at_pickup": []}
    overflow0 = 0
    for day in range(days + warmup):
        # advance to 06:00
        while city.hour % 24 != 6 or city.hour < day * 24 + 6:
            city.step()
            if policy == "sensor+cv" and city.hour % 24 == 18:
                # evening camera episode at every site: overflow event detection
                full_sites = {}
                for c in city.containers:
                    if c.x >= 1.0:
                        full_sites.setdefault(c.site_id, []).append(c)
                for site, cs in full_sites.items():
                    if rng.random() < ev_recall:
                        cv_flag.update(c.id for c in cs)
                n_sites = len({c.site_id for c in city.containers})
                for _ in range(n_sites):
                    if rng.random() < ev_fp_rate:  # false alarm at a random container
                        cv_flag.add(rng.choice(city.containers).id)
        if day == warmup:
            overflow0 = sum(c.overflow_h for c in city.containers)
            for k in tot:
                tot[k] = [] if isinstance(tot[k], list) else 0
        sel = []
        reading, trigger = {}, set()
        for c in city.containers:
            r = c.sensor(rng)
            h = hist[c.id]; h.append(r)
            reading[c.id] = r
            if policy == "fixed":
                if day % schedule[c.fraction] == 0:
                    sel.append(c)
            else:
                inc = [b - a for a, b in zip(h[-3:-1], h[-2:]) if b > a]
                rate = statistics_mean(inc) if inc else 0.0
                if r + rate >= theta or c.id in cv_flag:
                    trigger.add(c.fraction)
        if policy != "fixed":
            sel = [c for c in city.containers if c.fraction in trigger
                   and (reading[c.id] >= theta_low or c.id in cv_flag)]
        cv_flag.clear()
        stops = [vrp.Stop(c.id, c.lat, c.lon, max(c.x, 0.01) * c.volume_m3, c.fraction) for c in sel]
        if stops:
            plan = vrp.plan(DEPOT, stops, CAPACITY, solver)
            for f, p in plan.items():
                tot["km"] += p["km"]; tot["trips"] += len(p["trips"])
            tot["stops"] += len(stops)
            for c in sel:
                tot["fill_at_pickup"].append(c.x)
                c.x = 0.0
                if not c.sensor_ok:
                    c.stuck_value = rng.uniform(0.1, 0.4)
                hist[c.id].append(0.0)
    overflow = sum(c.overflow_h for c in city.containers) - overflow0
    return {"km": tot["km"], "stops": tot["stops"], "trips": tot["trips"], "overflow_h": overflow,
            "fill_at_pickup": st.mean(tot["fill_at_pickup"]) if tot["fill_at_pickup"] else 0.0}


def statistics_mean(v):
    return sum(v) / len(v)


def summarize(name, runs):
    row = {"config": name}
    for k in runs[0]:
        vals = [r[k] for r in runs]
        row[k] = round(st.mean(vals), 3)
        row[k + "_sd"] = round(st.stdev(vals), 3) if len(vals) > 1 else 0.0
    print(json.dumps(row, ensure_ascii=False))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "logistics_results.json"))
    a = ap.parse_args()
    S = range(a.seeds)
    res = {"policies": [], "solvers": [], "recall": []}
    fr = ["other", "plastic", "paper", "glass"]
    pol = [
        ("fixed (1,2,3,7)", dict(policy="fixed", sensor_failure=0.1)),
        ("fixed (1,1,2,7)", dict(policy="fixed", sensor_failure=0.1, schedule=dict(zip(fr, (1, 1, 2, 7))))),
        ("sensor, no failures", dict(policy="sensor", sensor_failure=0.0)),
        ("sensor, 10% failures", dict(policy="sensor", sensor_failure=0.1)),
        ("sensor+cv, 10% failures", dict(policy="sensor+cv", sensor_failure=0.1)),
    ]
    for name, kw in pol:
        p = kw.pop("policy")
        res["policies"].append(summarize(name, [run(p, "savings", s, a.days, **kw) for s in S]))
    for solver in ["nearest_neighbor", "savings"] + (["ortools"] if vrp.HAS_ORTOOLS else []):
        res["solvers"].append(summarize(solver, [run("sensor", solver, s, a.days, sensor_failure=0.0) for s in S]))
    for rec in (0.0, 0.3, 0.5, 0.7, 0.9):
        res["recall"].append(summarize(f"recall={rec}", [run("sensor+cv", "savings", s, a.days, ev_recall=rec) for s in S]))
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
