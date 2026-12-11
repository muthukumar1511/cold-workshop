"""Student planner task: theoretical recursive-greedy RG (Task 4a)."""

from __future__ import annotations

from typing import Iterable

from .lake import Lake
from .datatypes import Plan


def exhaustive_grg(
    lake: Lake,
    budget: float,
    start: int,
    end: int | None = None,
    committed: Iterable[int] = frozenset(),
    depth: int = 2,
) -> Plan:
    """Theoretical recursive-greedy RG(s, t, B, X, i).  **Use tiny budgets.**

    This is the literal recursion from Chekuri-Pal / Singh et al.  It is the
    baseline students implement first, before improving it into
    ``recursive_grg``.

    ``RG(s, t, B, X, i)``:

    1. If the shortest distance ``dist(s, t) > B``, return infeasible.
    2. Start with the direct shortest path ``P = s -> t``.
    3. If ``i == 0``, return ``P``.  This is the **direct-path base case**.
    4. Evaluate the incumbent ``m = f_X(P)``.
    5. For **every** hub cell ``v`` and **every** integer budget split
       ``B1 + B2 = B``:

       a. Solve ``P1 = RG(s, v, B1, X, i-1)``.
       b. Solve ``P2 = RG(v, t, B2, X U V(P1), i-1)``.
       c. Concatenate ``P = P1 . P2``.
       d. Keep it if ``f_X(P) > m``.

    6. Return the best path found.

    Here ``X`` is the set of already measured/committed cells and

        ``f_X(P) = MI(X U V(P)) - MI(X)``

    where ``V(P)`` excludes the dock.  The committed set is essential: the
    right recursion must not double-count information already measured on the
    left.

    This baseline is deliberately exponential:

        ``O((2 n B)^i * T_f)``

    where ``T_f`` is one reward evaluation.  On the default lake, budget 50 and
    depth 4 will not finish.  Use a tiny budget and depth (for example budget
    8, depth 2) to see the recursion, then improve it in Task 4b.

    Parameters
    ----------
    budget:
        Move budget.  Keep this small for the theoretical baseline.
    start, end:
        Walk endpoints.  ``end`` defaults to the dock.
    committed:
        Cells measured by earlier subproblems or robots.
    depth:
        Recursion depth ``i``.  ``depth=0`` is the direct-path base case.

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
    Write a nested ``solve(s, t, B, C, i)``.  Return ``None`` for infeasible
    subproblems.  Skip degenerate hubs ``v == s`` or ``v == t``.  A hub is only
    worth trying when ``dist(s,v) + dist(v,t) <= B``.  Concatenate
    ``P1 + P2[1:]`` at the hub.  Recompute the reward of the combined path
    against the *parent* committed set ``C``.
    """
    raise NotImplementedError("Task 4a: implement exhaustive_grg")
