"""Student planner task: improved recursive-greedy planner (Task 4b)."""

from __future__ import annotations

from typing import Iterable

from .lake import Lake
from .datatypes import Plan


def recursive_grg(
    lake: Lake,
    budget: float,
    start: int,
    end: int | None = None,
    committed: Iterable[int] = frozenset(),
    budget_split: str | float = "half",
    depth: int = 4,
    leaf_size: int = 8,
) -> Plan:
    """Improved recursive-greedy planner (Task 4b; start from Task 4a).

    This is the practical version students build after the literal
    ``exhaustive_grg`` baseline.  It still follows the recursive-greedy idea,
    but adds the engineering that makes it usable:

    - a base-case planner that returns a feasible incumbent walk,
    - one middle hub instead of every hub,
    - one or a few budget splits instead of every integer split,
    - a small leaf cutoff.

    The recursion works on a contiguous interval of ``lake.order``:

    1. Build a feasible incumbent walk for the whole interval with the base-case
       planner.
    2. Pick a middle cell ``hub``.
    3. Split the **move** budget and solve the left half as a walk from
       ``start`` to ``hub``.
    4. Commit every cell measured on the left walk into ``C``.
    5. Solve the right half as a walk from ``hub`` to ``end`` given ``C``.
    6. Keep the split only if it is feasible and improves the incumbent.

    The committed set ``C`` is the memory of the recursion: without it the
    right half would walk through cells already measured on the left and
    double-count their information.  The left and right walks concatenate at
    the hub; the cost is the sum of their move counts.

    Parameters
    ----------
    budget_split:
        ``"half"``, ``"proportional"``, ``"one_sided"`` or a float in (0, 1).
    depth:
        Maximum recursion depth.  ``depth=0`` is the base-case planner.
    leaf_size:
        Intervals with at most this many candidates go straight to the
        base-case planner.

    Returns
    -------
    Plan
        ``route`` is the full 4-connected walk; ``selected`` is every unique
        non-dock cell entered, excluding ``committed``; ``cost`` is the number
        of moves; ``info`` is the residual information
        ``MI(committed U selected) - MI(committed)``; ``feasible`` is True when
        ``cost <= budget``.

    Hint
    ----
    Write a nested ``solve(cands, B, s, t, C, d)``.  Start with a base-case
    planner to get the incumbent, then try the middle cell and the split(s).
    Return the best feasible plan.  Do not forget to check ``plan.feasible``
    before combining.
    """
    raise NotImplementedError("Task 4b: implement recursive_grg")
