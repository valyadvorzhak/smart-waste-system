import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vrp  # noqa: E402


def _stops(n=25, seed=1):
    rng = random.Random(seed)
    return [vrp.Stop(f"c{i}", 49.55 + rng.uniform(-0.02, 0.02), 25.59 + rng.uniform(-0.03, 0.03),
                     rng.uniform(0.3, 1.1), rng.choice(["plastic", "paper"])) for i in range(n)]


def test_every_stop_served_once_and_capacity_respected():
    stops = _stops()
    for solver in ("nearest_neighbor", "savings"):
        plan = vrp.plan((49.58, 25.635), stops, 5.0, solver)
        served = [s for p in plan.values() for t in p["trips"] for s in t]
        assert sorted(served) == sorted(s.id for s in stops)
        for p in plan.values():
            assert all(load <= 5.0 + 1e-9 for load in p["load_m3"])


def test_savings_not_worse_than_greedy_on_average():
    gain = []
    for seed in range(10):
        stops = _stops(seed=seed)
        nn = sum(p["km"] for p in vrp.plan((49.58, 25.635), stops, 5.0, "nearest_neighbor").values())
        sv = sum(p["km"] for p in vrp.plan((49.58, 25.635), stops, 5.0, "savings").values())
        gain.append(nn - sv)
    assert sum(gain) > 0
