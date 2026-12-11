"""4-connected grid path helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .lake import Lake


def grid_path(lake: Lake, a: int, b: int) -> list[int]:
    """Return a shortest 4-neighbour path from ``a`` to ``b``, inclusive."""
    a = int(a)
    b = int(b)
    path = [a]
    r, c = lake.rc(a)
    r2, c2 = lake.rc(b)
    while r != r2:
        r += 1 if r2 > r else -1
        path.append(lake.node(r, c))
    while c != c2:
        c += 1 if c2 > c else -1
        path.append(lake.node(r, c))
    return path


def expand_grid_route(lake: Lake, route: Sequence[int]) -> list[int]:
    """Expand a waypoint sequence into adjacent up/down/left/right steps."""
    route = [int(v) for v in route]
    if lake.movement != "grid4" or len(route) < 2:
        return route
    expanded = [route[0]]
    for a, b in zip(route[:-1], route[1:]):
        path = grid_path(lake, a, b)
        expanded.extend(path[1:])
    return expanded
