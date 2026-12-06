"""Fraction-aware capacitated vehicle routing (section 2.6, formulas 2.12-2.13).

Each fraction is collected by its own trucks, so the CVRP is solved independently for
every fraction f over the containers V_f that need service. Three solvers are provided:
  * nearest_neighbor – greedy baseline of the previous system version;
  * savings          – Clarke–Wright savings with 2-opt improvement (no dependencies);
  * ortools          – Google OR-Tools routing with guided local search (if installed).
"""
import math
import time
from dataclasses import dataclass

try:  # optional dependency
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    HAS_ORTOOLS = True
except Exception:  # pragma: no cover
    HAS_ORTOOLS = False


@dataclass
class Stop:
    id: str
    lat: float
    lon: float
    demand: float  # m3 of waste to pick up
    fraction: str = "other"


def haversine_km(a, b):
    r = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


ROAD_FACTOR = 1.3  # circuity of the street network relative to great-circle distance


def distance_matrix(points):
    n = len(points)
    return [[ROAD_FACTOR * haversine_km(points[i], points[j]) for j in range(n)] for i in range(n)]


def route_length(route, d):
    return sum(d[route[k]][route[k + 1]] for k in range(len(route) - 1))


def _split_capacity(order, demand, cap):
    """Split a giant tour (list of node indices, depot = 0 excluded) into capacity-feasible trips."""
    trips, cur, load = [], [], 0.0
    for i in order:
        if cur and load + demand[i] > cap:
            trips.append([0] + cur + [0]); cur, load = [], 0.0
        cur.append(i); load += demand[i]
    if cur:
        trips.append([0] + cur + [0])
    return trips


def nearest_neighbor(d, demand, cap):
    unvisited = set(range(1, len(d)))
    trips = []
    while unvisited:
        trip, load, cur = [0], 0.0, 0
        while True:
            cand = [j for j in unvisited if load + demand[j] <= cap]
            if not cand:
                break
            j = min(cand, key=lambda x: d[cur][x])
            trip.append(j); load += demand[j]; cur = j; unvisited.remove(j)
        if len(trip) == 1:  # a single stop exceeds capacity – serve it alone
            j = unvisited.pop(); trip.append(j)
        trips.append(trip + [0])
    return trips


def two_opt(route, d):
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                delta = (d[best[i - 1]][best[j]] + d[best[i]][best[j + 1]]
                         - d[best[i - 1]][best[i]] - d[best[j]][best[j + 1]])
                if delta < -1e-9:
                    best[i:j + 1] = reversed(best[i:j + 1])
                    improved = True
    return best


def savings(d, demand, cap):
    n = len(d)
    routes = {i: [i] for i in range(1, n)}
    where = {i: i for i in range(1, n)}
    load = {i: demand[i] for i in range(1, n)}
    s = sorted(((d[0][i] + d[0][j] - d[i][j], i, j) for i in range(1, n) for j in range(i + 1, n)), reverse=True)
    for sv, i, j in s:
        if sv <= 0:
            break
        ri, rj = where[i], where[j]
        if ri == rj or load[ri] + load[rj] > cap:
            continue
        a, b = routes[ri], routes[rj]
        # i and j must be route ends
        if a[-1] == i and b[0] == j:
            new = a + b
        elif a[0] == i and b[-1] == j:
            new = b + a
        elif a[0] == i and b[0] == j:
            new = a[::-1] + b
        elif a[-1] == i and b[-1] == j:
            new = a + b[::-1]
        else:
            continue
        routes[ri] = new; load[ri] += load[rj]
        del routes[rj], load[rj]
        for k in new:
            where[k] = ri
    return [two_opt([0] + r + [0], d) for r in routes.values()]


def ortools_cvrp(d, demand, cap, time_limit_s=2):
    if not HAS_ORTOOLS:
        raise RuntimeError("ortools is not installed")
    n = len(d)
    vehicles = max(1, math.ceil(sum(demand) / cap) + 1)
    scale = 1000
    man = pywrapcp.RoutingIndexManager(n, vehicles, 0)
    routing = pywrapcp.RoutingModel(man)
    cb = routing.RegisterTransitCallback(lambda a, b: int(d[man.IndexToNode(a)][man.IndexToNode(b)] * scale))
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    dem = routing.RegisterUnaryTransitCallback(lambda a: int(demand[man.IndexToNode(a)] * scale))
    routing.AddDimensionWithVehicleCapacity(dem, 0, [int(cap * scale)] * vehicles, True, "cap")
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromSeconds(time_limit_s)
    sol = routing.SolveWithParameters(p)
    trips = []
    for v in range(vehicles):
        idx = routing.Start(v); r = []
        while not routing.IsEnd(idx):
            r.append(man.IndexToNode(idx)); idx = sol.Value(routing.NextVar(idx))
        r.append(0)
        if len(r) > 2:
            trips.append(r)
    return trips


SOLVERS = {"nearest_neighbor": nearest_neighbor, "savings": savings, "ortools": ortools_cvrp}


def plan(depot, stops, capacity_m3=20.0, solver="savings"):
    """Plan routes separately for each fraction. Returns dict fraction -> plan."""
    if solver == "ortools" and not HAS_ORTOOLS:
        solver = "savings"
    out = {}
    for f in sorted({s.fraction for s in stops}):
        group = [s for s in stops if s.fraction == f]
        pts = [depot] + [(s.lat, s.lon) for s in group]
        d = distance_matrix(pts)
        demand = [0.0] + [s.demand for s in group]
        t0 = time.perf_counter()
        trips = SOLVERS[solver](d, demand, capacity_m3)
        ms = (time.perf_counter() - t0) * 1000
        out[f] = {
            "solver": solver,
            "trips": [[group[i - 1].id for i in t[1:-1]] for t in trips],
            "polylines": [[pts[i] for i in t] for t in trips],
            "km": round(sum(route_length(t, d) for t in trips), 2),
            "load_m3": [round(sum(demand[i] for i in t), 2) for t in trips],
            "solve_ms": round(ms, 1),
        }
    return out
