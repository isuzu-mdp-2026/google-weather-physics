"""LA / Orange County POC package: travel times match the package's example.py.

The package is git-ignored (commercial data), so these tests skip without it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_model.la_traffic import (
    DEFAULT_PACKAGE,
    LightPass,
    draw_light_stops,
    fastest_route,
    load_ground_truth,
    load_network,
    route_speed_profile,
)

needs_package = pytest.mark.skipif(not DEFAULT_PACKAGE.exists(), reason="POC traffic package not present")


@needs_package
def test_route_and_travel_time_match_package_example():
    network = load_network()
    truth = load_ground_truth("2025-11-12")
    departure = pd.Timestamp("2025-11-12 07:30").value / 1e9
    route = fastest_route(network, network.index["399912340#1"], network.index["399698791#1"],
                          departure, truth)
    profile = route_speed_profile(network, route, departure, truth, source="test")
    package_delay = sum(
        d for a, b in zip(route[:-1], route[1:]) for n, _, d, _ in network.next_edges[a] if n == b
    )
    assert len(route) == 117
    assert round(profile.distance_miles * 1.609344, 1) == 14.0
    assert round((profile.duration_seconds + package_delay) / 60, 1) == 18.8  # example.py prints 18.8


def test_light_stops_keep_average_delay_and_spacing():
    lights = [LightPass(0.5 + 0.2 * i, "straight", 8.0) for i in range(4000)]
    positions, waits = draw_light_stops(lights, 900.0, np.random.default_rng(0))
    assert abs(sum(waits) / len(lights) - 8.0) < 0.5  # same mean delay per light as the package
    assert np.all(np.diff(positions) >= 0.05)
