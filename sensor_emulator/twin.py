"""Digital twin of city container sites (section 2.6, formula 2.14).

x_i(t+1) = min(1, x_i(t) + lambda_i * g(h(t)) + eps_i(t)),  one step = 1 hour.
lambda_i – base hourly fill rate of container i (depends on fraction and district),
g(h)     – daily activity profile of residents (mean 1 over 24 h),
eps_i    – random fluctuation. Ultrasonic sensors observe x with noise and may fail (stuck value).
"""
import math
import random
from dataclasses import dataclass, field

CITY = "Чернівці"
CENTER = (48.2918, 25.9345)  # Chernivtsi, Old Town
DEPOT = (48.3225, 25.9515)   # vehicle depot (industrial zone on Khotynska St., north bank of the Prut)
# Residential districts used to place container sites (approximate centres; sites are spread
# within SITE_RADIUS_KM of a district centre so that none falls into the river, parks or the airfield).
DISTRICTS = {
    "Центр": (48.2918, 25.9345), "Університет": (48.2945, 25.9285), "Руська": (48.2880, 25.9550),
    "Калічанка": (48.2970, 25.9660), "Проспект Незалежності": (48.2740, 25.9420),
    "Південний масив": (48.2620, 25.9530), "Південний масив (захід)": (48.2650, 25.9380),
    "Гравітон": (48.2810, 25.9850), "Клокучка": (48.3030, 25.9040), "Роша": (48.2930, 25.8930),
    "Стинка": (48.2770, 25.9020), "Буковинська": (48.2690, 25.9290), "Садгора": (48.3375, 25.9720),
}
SITE_RADIUS_KM = 0.3

# fraction -> (container volume m3, daily fill range as share of volume)
FRACTION_SPEC = {
    "other": (1.1, (0.35, 0.70)),    # mixed municipal waste
    "plastic": (1.1, (0.20, 0.45)),
    "paper": (1.1, (0.10, 0.30)),
    "glass": (1.5, (0.04, 0.12)),
}

PROFILE = [0.3, 0.2, 0.2, 0.2, 0.3, 0.6, 1.4, 2.0, 1.8, 1.2, 1.0, 1.0,
           1.1, 1.0, 0.9, 0.9, 1.1, 1.5, 2.0, 2.1, 1.7, 1.2, 0.7, 0.4]
_m = sum(PROFILE) / 24
PROFILE = [p / _m for p in PROFILE]


@dataclass
class Container:
    id: str
    site_id: str
    fraction: str
    lat: float
    lon: float
    volume_m3: float
    rate: float            # lambda: share of volume per hour (mean)
    x: float = 0.0         # true fill level 0..1
    overflow_h: int = 0    # hours spent full (waste outside the container)
    sensor_ok: bool = True
    stuck_value: float = 0.0

    def sensor(self, rng, noise=0.03):
        if not self.sensor_ok:
            return self.stuck_value
        return min(1.0, max(0.0, self.x + rng.gauss(0, noise)))


@dataclass
class City:
    containers: list
    hour: int = 0
    rng: random.Random = field(default_factory=random.Random)

    def step(self):
        h = self.hour % 24
        for c in self.containers:
            eps = self.rng.gauss(0, c.rate * 0.5)
            c.x = min(1.0, max(0.0, c.x + c.rate * PROFILE[h] + eps))
            if c.x >= 1.0:
                c.overflow_h += 1
        self.hour += 1

    def by_id(self):
        return {c.id: c for c in self.containers}


def make_city(n_sites=30, seed=0, sensor_failure=0.0):
    rng = random.Random(seed)
    cs = []
    names = list(DISTRICTS)
    for s in range(n_sites):
        c_lat, c_lon = DISTRICTS[names[s % len(names)]]
        r = SITE_RADIUS_KM * math.sqrt(rng.random())  # km from the district centre
        a = rng.random() * 2 * math.pi
        lat = c_lat + r * math.cos(a) / 111.0
        lon = c_lon + r * math.sin(a) / (111.0 * math.cos(math.radians(c_lat)))
        density = rng.uniform(0.7, 1.4)  # residential density of the district
        for f, (vol, (lo, hi)) in FRACTION_SPEC.items():
            daily = rng.uniform(lo, hi) * density
            c = Container(id=f"S{s:02d}-{f}", site_id=f"S{s:02d}", fraction=f,
                          lat=lat + rng.uniform(-1, 1) * 1e-4, lon=lon + rng.uniform(-1, 1) * 1e-4,
                          volume_m3=vol, rate=daily / 24, x=rng.uniform(0, 0.5))
            if rng.random() < sensor_failure:
                c.sensor_ok = False
                c.stuck_value = rng.uniform(0.1, 0.4)
            cs.append(c)
    return City(cs, rng=rng)


def export_sites(path, n_sites=30, seed=0):
    """Write the twin's sites (seed 0) to data/sites.json used by core_service and the emulator."""
    import json
    city = make_city(n_sites=n_sites, seed=seed)
    sites = {}
    for c in city.containers:
        st = sites.setdefault(c.site_id, {"id": c.site_id, "name": f"Майданчик {c.site_id[1:]}",
                                          "lat": round(c.lat, 6), "lon": round(c.lon, 6),
                                          "camera": True, "containers": []})
        st["containers"].append({"id": c.id, "fraction": c.fraction, "volume_m3": c.volume_m3,
                                 "rate_per_h": round(c.rate, 5), "initial_fill": round(c.x, 3)})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"city": CITY, "depot": {"lat": DEPOT[0], "lon": DEPOT[1]}, "sites": list(sites.values())},
                  f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    import os
    export_sites(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "sites.json"))
