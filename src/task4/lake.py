"""Lake simulator, GP covariance, mutual information and route costs.

The lake is a rectangular grid of candidate measurement cells.  The bloom is a
sample from a Gaussian process with an RBF kernel.  The planner only needs the
covariance, not the sampled values: for a GP the posterior variance depends on
*where* we measure, not on *what* we measured.

This is a self-contained copy of the provided lake module, bundled so the task
folders run standalone with only numpy / scipy / matplotlib.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from .datatypes import KernelParams, Plan
from .routes import grid_path


def _as_index_set(values: Iterable[int] | None) -> set[int]:
    if values is None:
        return set()
    return {int(v) for v in values}


def _logdet(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    sign, value = np.linalg.slogdet(matrix)
    if sign <= 0:
        # A covariance matrix should be positive definite.  A tiny jitter is
        # cheaper than failing an entire experiment on a numerical edge case.
        jitter = 1e-10 * max(1.0, float(np.trace(matrix)) / max(1, matrix.shape[0]))
        sign, value = np.linalg.slogdet(matrix + jitter * np.eye(matrix.shape[0]))
    return float(value)


class Lake:
    """A simulated lake with a GP bloom field and a set of candidate cells.

    By default the boat moves only up/down/left/right on the grid, so
    ``dist`` is the shortest 4-neighbour path length (Manhattan on this full
    grid).  ``movement="euclidean"`` restores straight-line travel.
    """

    def __init__(
        self,
        seed: int = 0,
        shape: tuple[int, int] = (10, 17),
        cell_width: float = 10.0,
        kernel: KernelParams | None = None,
        dock: int | tuple[int, int] = (0, 0),
        n_docks: int = 1,
        movement: str = "grid4",
    ) -> None:
        if movement not in ("grid4", "euclidean"):
            raise ValueError("movement must be 'grid4' or 'euclidean'")
        self.seed = int(seed)
        self.shape = (int(shape[0]), int(shape[1]))
        self.cell_width = float(cell_width)
        self.kernel = kernel if kernel is not None else KernelParams()
        self.movement = movement

        rows, cols = self.shape
        rr, cc = np.mgrid[0:rows, 0:cols]
        self.rows = rows
        self.cols = cols
        self.coords = np.column_stack(
            [cc.ravel() * self.cell_width, rr.ravel() * self.cell_width]
        ).astype(float)
        self.N = int(self.coords.shape[0])

        # Travel cost and bloom covariance are different things.  The boat
        # moves on the 4-connected grid (up/down/left/right); the bloom still
        # uses an isotropic Euclidean RBF kernel.
        node_rows = np.arange(self.N) // self.cols
        node_cols = np.arange(self.N) % self.cols
        if movement == "euclidean":
            self.dist = cdist(self.coords, self.coords)
        else:
            self.dist = (
                np.abs(node_rows[:, None] - node_rows[None, :])
                + np.abs(node_cols[:, None] - node_cols[None, :])
            ).astype(float) * self.cell_width

        d2 = cdist(self.coords, self.coords, "sqeuclidean")
        self.field_cov = self.kernel.signal_var * np.exp(
            -0.5 * d2 / (self.kernel.lengthscale**2)
        )
        self.cov = self.field_cov + self.kernel.noise_var * np.eye(self.N)
        self.diag_cov = np.diag(self.cov).copy()
        self.logdet_cov = _logdet(self.cov)

        self.order = self._serpentine_order()
        self.dock = self._resolve_dock(dock)
        self.docks = self._make_docks(n_docks)

        rng = np.random.default_rng(self.seed)
        jitter = 1e-9 * np.eye(self.N)
        self.true_field = rng.multivariate_normal(
            np.zeros(self.N), self.field_cov + jitter, method="cholesky"
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _serpentine_order(self) -> list[int]:
        order: list[int] = []
        for r in range(self.rows):
            columns = range(self.cols) if r % 2 == 0 else range(self.cols - 1, -1, -1)
            for c in columns:
                order.append(r * self.cols + c)
        return order

    def _resolve_dock(self, dock: int | tuple[int, int]) -> int:
        if isinstance(dock, tuple):
            r, c = dock
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"dock {(r, c)} is outside the lake")
            return int(r * self.cols + c)
        dock = int(dock)
        if not (0 <= dock < self.N):
            raise ValueError(f"dock index {dock} is outside the lake")
        return dock

    def _make_docks(self, n_docks: int) -> list[int]:
        if n_docks <= 1:
            return [self.dock]
        corners = [
            (0, 0),
            (0, self.cols - 1),
            (self.rows - 1, 0),
            (self.rows - 1, self.cols - 1),
        ]
        docks = [self._resolve_dock(c) for c in corners[: min(n_docks, 4)]]
        if self.dock not in docks:
            docks[0] = self.dock
        return docks

    def rc(self, node: int) -> tuple[int, int]:
        """Return the (row, column) of a node id."""
        return int(node) // self.cols, int(node) % self.cols

    def node(self, row: int, col: int) -> int:
        """Return the node id of a (row, column) cell."""
        return int(row) * self.cols + int(col)

    # ------------------------------------------------------------------
    # Mutual information
    # ------------------------------------------------------------------
    def mi(
        self,
        selected: Iterable[int] | None = None,
        conditioned_on: Iterable[int] | None = None,
    ) -> float:
        """Mutual information between measured cells and the rest of the lake.

        ``A = conditioned_on U selected`` is treated as measured; the
        complement ``V \\ A`` is the unmeasured remainder.  The value is

            0.5 * (logdet(cov_AA) + logdet(cov_CC) - logdet(cov_VV)).
        """
        measured = _as_index_set(conditioned_on) | _as_index_set(selected)
        a = sorted(measured)
        c = [i for i in range(self.N) if i not in measured]
        value = 0.5 * (
            _logdet(self.cov[np.ix_(a, a)])
            + _logdet(self.cov[np.ix_(c, c)])
            - self.logdet_cov
        )
        return float(value)

    def gains_all(
        self,
        selected: Iterable[int] | None = None,
        conditioned_on: Iterable[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Marginal MI gain of adding each unmeasured cell.

        Returns ``(nodes, gains)``.  For ``A = conditioned_on U selected`` and
        ``B = V \\ A`` the marginal gain of ``x in B`` is

            0.5 * log( var(x | A) / var(x | B \\ {x}) ).

        This is the exact difference ``MI(A U {x}; rest) - MI(A; rest)`` and is
        much cheaper than recomputing two log-determinants per candidate.
        """
        a = sorted(_as_index_set(conditioned_on) | _as_index_set(selected))
        b = np.array([i for i in range(self.N) if i not in set(a)], dtype=int)
        if b.size == 0:
            return b, np.zeros(0, dtype=float)

        if a:
            k_aa = self.cov[np.ix_(a, a)]
            factor = cho_factor(k_aa, lower=True, check_finite=False)
            k_ab = self.cov[np.ix_(a, b)]
            solved = cho_solve(factor, k_ab, check_finite=False)
            numerator = self.diag_cov[b] - np.sum(k_ab * solved, axis=0)
        else:
            numerator = self.diag_cov[b].copy()

        k_bb = self.cov[np.ix_(b, b)]
        inv_bb = np.linalg.inv(k_bb)
        denominator = 1.0 / np.diag(inv_bb)

        numerator = np.maximum(numerator, 1e-15)
        denominator = np.maximum(denominator, 1e-15)
        gains = 0.5 * np.log(numerator / denominator)
        return b, gains

    # ------------------------------------------------------------------
    # Route costs
    # ------------------------------------------------------------------
    def route_travel(self, route: Sequence[int]) -> float:
        """Number of 4-neighbour moves along a route.

        The route is normally an adjacent grid walk.  If a caller passes a
        non-adjacent waypoint sequence, this returns the Manhattan move count
        that the walk would need.
        """
        if len(route) < 2:
            return 0.0
        route_array = np.asarray(route, dtype=int)
        rows = route_array // self.cols
        cols = route_array % self.cols
        return float(
            np.sum(np.abs(np.diff(rows)) + np.abs(np.diff(cols)))
        )

    def route_cost(self, route: Sequence[int]) -> float:
        """Battery cost: the number of moves along the route."""
        return self.route_travel(route)

    def is_feasible(
        self,
        route: Sequence[int],
        selected: Iterable[int] | None,
        budget: float,
        start: int,
        end: int,
        committed: Iterable[int] | None = None,
        tol: float = 1e-7,
    ) -> bool:
        """Check a 4-connected walk, the measured set, and the move budget.

        ``selected`` must be exactly the set of unique cells on the route,
        excluding the dock and any already-committed cells.  Revisits are
        allowed; they cost moves but do not add a new measurement.
        """
        route = [int(v) for v in route]
        selected_set = _as_index_set(selected)
        committed_set = _as_index_set(committed)
        if not route:
            return False
        if route[0] != int(start) or route[-1] != int(end):
            return False
        if any(v < 0 or v >= self.N for v in route):
            return False
        for a, b in zip(route[:-1], route[1:]):
            ra, ca = self.rc(a)
            rb, cb = self.rc(b)
            if abs(ra - rb) + abs(ca - cb) != 1:
                return False
        expected = set(route) - {self.dock} - committed_set
        if selected_set != expected:
            return False
        return self.route_cost(route) <= float(budget) + tol

    # ------------------------------------------------------------------
    # Measurements and reconstruction
    # ------------------------------------------------------------------
    def sample(
        self,
        selected: Iterable[int] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample noisy bloom measurements at the selected cells.

        The returned array follows the input order.  This matters when a caller
        builds a coordinate matrix and a measurement vector together.
        """
        if selected is None:
            nodes = np.zeros(0, dtype=int)
        else:
            nodes = np.asarray([int(v) for v in selected], dtype=int)
        if nodes.size == 0:
            return np.zeros(0, dtype=float)
        generator = rng if rng is not None else np.random.default_rng(self.seed + 17)
        noise = np.sqrt(self.kernel.noise_var) * generator.normal(size=nodes.size)
        return self.true_field[nodes] + noise

    def posterior_mean_var(
        self,
        selected: Iterable[int] | None,
        y: np.ndarray,
        test_nodes: Iterable[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """GP posterior mean and latent variance at the test cells.

        This is a provided reference implementation.  Students implement their
        own ``gp_posterior``; the evaluator uses this one so that a missing
        task does not break the rest of the sandbox.
        """
        train = (
            np.zeros(0, dtype=int)
            if selected is None
            else np.asarray([int(v) for v in selected], dtype=int)
        )
        test = (
            np.arange(self.N, dtype=int)
            if test_nodes is None
            else np.asarray([int(v) for v in test_nodes], dtype=int)
        )
        if train.size == 0:
            return np.zeros(test.size), np.diag(self.field_cov)[test].copy()

        y = np.asarray(y, dtype=float)
        k_ss = self.cov[np.ix_(train, train)]
        k_s = self.field_cov[np.ix_(train, test)]
        factor = cho_factor(k_ss, lower=True, check_finite=False)
        mean = k_s.T @ cho_solve(factor, y, check_finite=False)
        solved = cho_solve(factor, k_s, check_finite=False)
        var = np.diag(self.field_cov)[test] - np.sum(k_s * solved, axis=0)
        return mean, np.maximum(var, 0.0)

    def rmse(
        self,
        selected: Iterable[int] | None,
        rng: np.random.Generator | None = None,
        test_nodes: Iterable[int] | None = None,
    ) -> float:
        """Reconstruction RMSE of the bloom field after measuring ``selected``."""
        selected_nodes = sorted(_as_index_set(selected))
        test = (
            np.arange(self.N, dtype=int)
            if test_nodes is None
            else np.asarray(sorted(_as_index_set(test_nodes)), dtype=int)
        )
        y = self.sample(selected_nodes, rng=rng)
        mean, _ = self.posterior_mean_var(
            selected_nodes, y, test_nodes=test
        )
        return float(np.sqrt(np.mean((mean - self.true_field[test]) ** 2)))


def make_lake(
    seed: int = 0,
    shape: tuple[int, int] = (10, 17),
    cell_width: float = 10.0,
    lengthscale: float = 40.0,
    signal_var: float = 1.0,
    noise_var: float = 0.01,
    dock: int | tuple[int, int] = (0, 0),
    n_docks: int = 1,
    movement: str = "grid4",
) -> Lake:
    """Create a simulated lake with a GP bloom field."""
    kernel = KernelParams(
        lengthscale=float(lengthscale),
        signal_var=float(signal_var),
        noise_var=float(noise_var),
    )
    return Lake(
        seed=seed,
        shape=shape,
        cell_width=cell_width,
        kernel=kernel,
        dock=dock,
        n_docks=n_docks,
        movement=movement,
    )

def plannerA(
    lake: Lake,
    budget: float,
    start: int | None = None,
) -> Plan:
    start = lake.dock if start is None else int(start)

    cells = []
    for r in range(0, lake.rows):
        columns = range(lake.cols) if r % 2 == 0 else range(lake.cols - 1, -1, -1)
        for c in columns:
            node = lake.node(r, c)
            if node != start:
                cells.append(node)

    route = [start]
    current = start
    cost = 0.0
    for node in cells:
        path = grid_path(lake, current, node)
        path_moves = len(path) - 1
        if cost + path_moves + lake.route_travel([node, start]) > budget + 1e-9:
            break
        route.extend(path[1:])
        cost += path_moves
        current = node

    return_path = grid_path(lake, current, start)
    route.extend(return_path[1:])
    cost += len(return_path) - 1

    selected = sorted(set(route) - {lake.dock})
    return Plan(route=route, selected=selected, info=lake.mi(selected),
                cost=cost, feasible=cost <= budget + 1e-9, stats={"baseline": "lawnmower"})


def plannerB(
    lake: Lake,
    budget: float,
    start: int,
    end: int,
    committed: Iterable[int] = frozenset(),
) -> Plan:
    committed = {int(v) for v in committed}
    selected = set()
    route = [int(start)]
    cost = 0.0
    current = int(start)

    if int(start) != lake.dock and int(start) not in committed:
        selected.add(int(start))

    while True:
        nodes, gains = lake.gains_all(selected, conditioned_on=committed)
        gain = {int(n): float(g) for n, g in zip(nodes, gains)}

        r, c = lake.rc(current)
        best = None
        best_gain = 0.0
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < lake.rows and 0 <= cc < lake.cols):
                continue
            n = lake.node(rr, cc)
            if n == lake.dock or n in committed or n in selected:
                continue
            if gain.get(n, 0.0) <= 0:
                continue
            if cost + 1 + lake.route_travel([n, int(end)]) > budget + 1e-9:
                continue
            if gain[n] > best_gain:
                best_gain = gain[n]
                best = n

        if best is None:
            break
        route.append(best)
        selected.add(best)
        cost += 1
        current = best

    return_path = grid_path(lake, current, int(end))
    route.extend(return_path[1:])
    for cell in return_path[1:]:
        if cell != lake.dock and cell not in committed and cell not in selected:
            selected.add(cell)
    cost += len(return_path) - 1

    selected = sorted(selected)
    info = lake.mi(selected, conditioned_on=committed) - lake.mi(conditioned_on=committed)
    return Plan(route=route, selected=selected, info=info, cost=cost,
                feasible=cost <= budget + 1e-9, stats={"baseline": "myopic"})