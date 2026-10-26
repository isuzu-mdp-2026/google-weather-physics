"""Isuzu POC traffic package (LA / Orange County): road network, measured speeds, forecasts.

The package (``data/poc_route_planning_v1``, git-ignored: commercial data, project use
only) gives speeds per corridor every 5 minutes, measured ("ground truth") and forecast
up to 2 hours ahead. This module follows the package README's travel-time rule:

  1. each edge: length / speed of its corridor in the interval the edge is entered
  2. each step to the next edge: ``via_length_m`` at the next edge's speed
  3. each step through a traffic light: ``signal_delay_s`` (33 s left, 8 s straight, 24 s right)

and turns one route into a ``RouteSpeedProfile`` that ``generate_segment_speed_trace``
can drive, with stops at some of the traffic lights.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from pathlib import Path
from typing import Sequence

import numpy as np

from .segment_traffic import RouteSpeedProfile, SegmentSpeed


DEFAULT_PACKAGE = Path(__file__).resolve().parent.parent / "data" / "poc_route_planning_v1"
DAYS = ("2025-11-12", "2025-11-18", "2025-11-22", "2025-11-23")
WEEKEND_DAYS = ("2025-11-22", "2025-11-23")
INTERVAL_SECONDS = 300.0
MIN_SPEED_KMH = 5.0  # same floor as the package's example.py
KMH_TO_MPH = 0.621371192
M_TO_MILES = 1.0 / 1609.344

# Assumed, not sourced: the share of passes through a light where the truck actually
# stops. The wait is the package delay divided by this share, so the average delay per
# pass still equals the package value (33 / 8 / 24 s).
STOP_PROBABILITY = {"left": 0.7, "straight": 0.4, "right": 0.6, "uturn": 0.7}
MIN_STOP_GAP_MILES = 0.05  # about 80 m


def _seconds(timestamp) -> float:
    """Local wall-clock time as seconds (pandas Timestamp or numpy datetime64)."""
    return np.datetime64(timestamp, "ns").astype("int64") / 1e9


@dataclass
class RoadNetwork:
    edge_ids: list[str]
    index: dict[str, int]
    length_m: np.ndarray
    corridor: np.ndarray            # corridor id of each edge
    speed_limit_kmh: np.ndarray
    is_virtual: np.ndarray
    next_edges: list[list[tuple[int, float, float, str]]]  # (to edge, via m, delay s, turn)


def load_network(package: Path = DEFAULT_PACKAGE) -> RoadNetwork:
    import pandas as pd

    edges = pd.read_csv(package / "network" / "edges.csv", dtype={"edge_id": str})
    connections = pd.read_csv(
        package / "network" / "connections.csv",
        dtype={"from_edge": str, "to_edge": str, "traffic_light": str},
        keep_default_na=False,
    )
    edge_ids = edges["edge_id"].tolist()
    index = {edge: i for i, edge in enumerate(edge_ids)}
    next_edges: list[list[tuple[int, float, float, str]]] = [[] for _ in edge_ids]
    for row in connections.itertuples():
        next_edges[index[row.from_edge]].append(
            (index[row.to_edge], float(row.via_length_m), float(row.signal_delay_s), str(row.turn))
        )
    return RoadNetwork(
        edge_ids=edge_ids,
        index=index,
        length_m=edges["length_m"].to_numpy(float),
        corridor=edges["corridor_id"].to_numpy(int),
        speed_limit_kmh=edges["speed_limit_kmh"].to_numpy(float),
        is_virtual=edges["is_virtual"].to_numpy(bool),
        next_edges=next_edges,
    )


@dataclass
class SpeedTable:
    """Speeds per corridor for consecutive 5-minute intervals starting at ``start_s``."""

    start_s: float
    speeds_kmh: np.ndarray  # [interval, corridor id]

    def speed_kmh(self, corridor: int, time_s: float) -> float:
        # Before the first interval: first row. After the last (beyond a forecast's
        # 2 hours): last row, as example.py does.
        k = int((time_s - self.start_s) // INTERVAL_SECONDS)
        k = min(max(k, 0), len(self.speeds_kmh) - 1)
        return max(float(self.speeds_kmh[k, corridor]), MIN_SPEED_KMH)


def _corridor_columns(frame, time_column: str) -> tuple[np.ndarray, np.ndarray]:
    times = np.sort(frame[time_column].unique())
    rows = np.searchsorted(times, frame[time_column].to_numpy())
    table = np.full((len(times), int(frame["corridor_id"].max()) + 1), np.nan, dtype=float)
    table[rows, frame["corridor_id"].to_numpy()] = frame["speed_kmh"].to_numpy(float)
    return times, table


def load_ground_truth(day: str, package: Path = DEFAULT_PACKAGE) -> SpeedTable:
    import pandas as pd

    frame = pd.read_parquet(package / "ground_truth" / f"{day}.parquet")
    times, table = _corridor_columns(frame, "time")
    return SpeedTable(_seconds(times[0]), table)


class ForecastDay:
    """All forecasts of one day; ``issued_at`` gives the 2-hour forecast made at a time."""

    def __init__(self, day: str, package: Path = DEFAULT_PACKAGE):
        import pandas as pd

        frame = pd.read_parquet(package / "forecasts" / f"{day}.parquet")
        self.issue_times = np.sort(frame["issue_time"].unique())
        issue = np.searchsorted(self.issue_times, frame["issue_time"].to_numpy())
        horizon = frame["horizon"].to_numpy(int) - 1
        self.table = np.full(
            (len(self.issue_times), 24, int(frame["corridor_id"].max()) + 1), np.nan, dtype=np.float32
        )
        self.table[issue, horizon, frame["corridor_id"].to_numpy()] = frame["speed_kmh"].to_numpy()

    def issued_at(self, issue_time) -> SpeedTable:
        k = int(np.searchsorted(self.issue_times, np.datetime64(issue_time, "ns")))
        if k >= len(self.issue_times) or self.issue_times[k] != np.datetime64(issue_time, "ns"):
            raise ValueError(f"no forecast issued at {issue_time}")
        return SpeedTable(_seconds(self.issue_times[k]), self.table[k].astype(float))


def _edge_seconds(network: RoadNetwork, edge: int, time_s: float, speeds: SpeedTable) -> float:
    return network.length_m[edge] / (speeds.speed_kmh(network.corridor[edge], time_s) / 3.6)


def fastest_route(
    network: RoadNetwork, origin: int, destination: int, departure_s: float, speeds: SpeedTable
) -> list[int] | None:
    """Time-dependent Dijkstra, as in the package's example.py. ``None`` if unreachable."""
    first = departure_s + _edge_seconds(network, origin, departure_s, speeds)
    arrival = {origin: first}
    came_from = {origin: -1}
    finished: set[int] = set()
    queue = [(first, origin)]
    while queue:
        now, edge = heapq.heappop(queue)
        if edge in finished:
            continue
        finished.add(edge)
        if edge == destination:
            break
        for nxt, via_m, delay_s, _ in network.next_edges[edge]:
            speed = speeds.speed_kmh(network.corridor[nxt], now) / 3.6
            t = now + via_m / speed + delay_s
            t += _edge_seconds(network, nxt, t, speeds)
            if t < arrival.get(nxt, np.inf):
                arrival[nxt] = t
                came_from[nxt] = edge
                heapq.heappush(queue, (t, nxt))
    if destination not in arrival:
        return None
    route, edge = [], destination
    while edge != -1:
        route.append(edge)
        edge = came_from[edge]
    return route[::-1]


@dataclass(frozen=True)
class LightPass:
    position_miles: float
    turn: str
    delay_s: float


def route_lights(network: RoadNetwork, route: Sequence[int]) -> list[LightPass]:
    """Traffic lights along a route, at the start of the edge after each light."""
    lights, miles = [], network.length_m[route[0]] * M_TO_MILES
    for prev, edge in zip(route[:-1], route[1:]):
        via_m, delay_s, turn = next((v, d, t) for n, v, d, t in network.next_edges[prev] if n == edge)
        miles += via_m * M_TO_MILES
        if delay_s > 0:
            lights.append(LightPass(miles, turn, delay_s))
        miles += network.length_m[edge] * M_TO_MILES
    return lights


def draw_light_stops(
    lights: Sequence[LightPass], distance_miles: float, rng: np.random.Generator
) -> tuple[list[float], list[float]]:
    """Pick which lights the truck stops at (``STOP_PROBABILITY``) and how long it waits."""
    positions, waits = [], []
    for light in lights:
        p = STOP_PROBABILITY.get(light.turn, 0.5)
        if rng.random() >= p:
            continue
        position = light.position_miles
        if not MIN_STOP_GAP_MILES <= position <= distance_miles - MIN_STOP_GAP_MILES:
            continue  # at the very start or end the truck is stopped anyway
        if positions and position - positions[-1] < MIN_STOP_GAP_MILES:
            continue  # lights this close are one intersection: one stop
        positions.append(position)
        waits.append(light.delay_s / p)
    return positions, waits


def route_speed_profile(
    network: RoadNetwork,
    route: Sequence[int],
    departure_s: float,
    speeds: SpeedTable,
    *,
    stop_waits_s: Sequence[float] = (),
    source: str,
) -> RouteSpeedProfile:
    """Drive a route on a speed table with the package rule and return it as a profile.

    Each segment is one edge plus the stretch through the junction before it, at the
    edge's corridor speed; the empty-road speed is the edge's speed limit. The duration
    is the moving time plus the waits at the lights where the truck stops, so the trace
    builder's speed calibration only has to match the moving part.
    """
    segments, miles, t = [], 0.0, departure_s
    for i, edge in enumerate(route):
        via_m = delay_s = 0.0
        if i:
            via_m, delay_s, _ = next(
                (v, d, turn) for n, v, d, turn in network.next_edges[route[i - 1]] if n == edge
            )
        kmh = speeds.speed_kmh(network.corridor[edge], t)
        t += via_m / (kmh / 3.6) + delay_s
        kmh = speeds.speed_kmh(network.corridor[edge], t)  # speed in the interval the edge is entered
        length_m = via_m + network.length_m[edge]
        t += network.length_m[edge] / (kmh / 3.6)
        segments.append(SegmentSpeed(
            miles, miles + length_m * M_TO_MILES, kmh * KMH_TO_MPH,
            float(network.speed_limit_kmh[edge]) * KMH_TO_MPH,
        ))
        miles += length_m * M_TO_MILES
    package_delay = sum(
        d for prev, edge in zip(route[:-1], route[1:])
        for n, _, d, _ in network.next_edges[prev] if n == edge
    )
    moving_s = (t - departure_s) - package_delay
    free_flow_s = sum((s.end_miles - s.start_miles) / s.free_flow_mph * 3600 for s in segments)
    return RouteSpeedProfile(
        source=source,
        requested_at="",
        departure_time=str(np.datetime64(int(departure_s), "s")),
        distance_miles=miles,
        duration_seconds=moving_s + float(sum(stop_waits_s)),
        free_flow_duration_seconds=free_flow_s,
        segments=tuple(segments),
        warnings=("flat_road_assumed",),
    )


__all__ = [
    "DAYS",
    "DEFAULT_PACKAGE",
    "ForecastDay",
    "LightPass",
    "RoadNetwork",
    "STOP_PROBABILITY",
    "SpeedTable",
    "WEEKEND_DAYS",
    "draw_light_stops",
    "fastest_route",
    "load_ground_truth",
    "load_network",
    "route_lights",
    "route_speed_profile",
]
