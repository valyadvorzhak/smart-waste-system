"""Digital twin of city container sites (section 2.6, formula 2.14).

x_i(t+1) = min(1, x_i(t) + lambda_i * g(h(t)) + eps_i(t)),  one step = 1 hour.
lambda_i – base hourly fill rate of container i (depends on fraction and district),
g(h)     – daily activity profile of residents (mean 1 over 24 h),
eps_i    – random fluctuation. Ultrasonic sensors observe x with noise and may fail (stuck value).
"""
import math
import random
from dataclasses import dataclass, field

CENTER = (49.5535, 25.5948)  # Ternopil
DEPOT = (49.5800, 25.6350)   # vehicle depot (north-east industrial zone)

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
    for s in range(n_sites):
        r = 2.2 * math.sqrt(rng.random())  # km from the centre
        a = rng.random() * 2 * math.pi
        lat = CENTER[0] + r * math.cos(a) / 111.0
        lon = CENTER[1] + r * math.sin(a) / (111.0 * math.cos(math.radians(CENTER[0])))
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
