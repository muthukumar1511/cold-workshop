"""Shared data types for the GRG informative-path-planning sandbox."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class KernelParams:
    """RBF kernel parameters.

    The covariance used for observations is
    ``signal_var * exp(-0.5 * d^2 / lengthscale^2) + noise_var * I``.
    """

    lengthscale: float = 40.0
    signal_var: float = 1.0
    noise_var: float = 0.01


@dataclass
class Plan:
    """A single-robot plan.

    Attributes
    ----------
    route:
        A 4-connected walk, including the start and end nodes.  Revisits are
        allowed.
    selected:
        Every unique non-dock cell entered on the route, excluding cells in
        the committed set.
    info:
        Mutual information of ``selected`` against the rest of the lake.
    cost:
        Number of moves along the route (the battery cost).
    feasible:
        True when ``cost <= budget`` for the budget the plan was built with.
    stats:
        Free-form counters (memo hits, greedy calls, depth, ...).
    """

    route: list[int]
    selected: list[int]
    info: float
    cost: float
    feasible: bool = True
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class FleetPlan:
    """A multi-robot plan produced by sequential allocation."""

    plans: list[Plan]
    selected: list[int]
    info: float
    cost: float
    feasible: bool = True
    stats: dict[str, Any] = field(default_factory=dict)
