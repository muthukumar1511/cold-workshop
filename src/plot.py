import functools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "plots"
FIG_DPI = 150
GRID_ROWS, GRID_COLS = 10, 17
FIELD_CMAP = "viridis"

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
INK, MUTED, LINE = "#1E1917", "#665C55", "#E7DCCD"
MAROON, MAROON_DARK, SAND, GOLD, CREAM = "#7A1F2E", "#561522", "#F6EAD6", "#EFD9B8", "#FBF8F3"
WARM_GRAY = "#9C928A"  # neutral baseline series
TEAL, GOLD_DARK, BLUE = "#0E8F86", "#B47C1C", "#4A6CD0"  # categorical, CVD-checked
# Light -> dark maroon steps for ordered series (few -> many samples).
MAROON_RAMP = ["#D9A893", "#C07766", "#A24A4C", MAROON, MAROON_DARK, "#360B13"]
GAIN_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "gain", [CREAM, SAND, GOLD, "#C98A7A", MAROON, MAROON_DARK])
STYLE_RC = {
    "figure.facecolor": CREAM, "savefig.facecolor": CREAM, "axes.facecolor": "white",
    "font.size": 10.5, "axes.edgecolor": LINE, "axes.labelcolor": INK, "text.color": INK,
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": LINE, "grid.linewidth": 0.8, "grid.alpha": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": FIG_DPI,
    "savefig.pad_inches": 0.4,  # margin around the saved image
}

LAKE_ELL, LAKE_SIGNAL, LAKE_NOISE, CELL = 40.0, 1.0, 0.01, 10.0
N_FIELDS = 20


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def task_plot(task: int):
    """Run a plot function in the shared style; print TODO while the task is a stub."""
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper():
            try:
                with plt.rc_context(STYLE_RC):
                    fn()
            except NotImplementedError as e:
                plt.close("all")
                print(f"TODO (task {task}): {e}")
        return wrapper
    return decorate


def _save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def _grid_coords(rows: int = GRID_ROWS, cols: int = GRID_COLS) -> np.ndarray:
    """Cell centres in metres, same layout as ``Lake.coords`` (x = column, y = row)."""
    rr, cc = np.mgrid[0:rows, 0:cols]
    return np.column_stack([cc.ravel() * CELL, rr.ravel() * CELL]).astype(float)


def _grid_map(ax, values, cmap, vmin, vmax):
    """Lake map panel: no ticks, grid or frame."""
    ax.imshow(np.asarray(values).reshape(GRID_ROWS, GRID_COLS), origin="lower", cmap=cmap,
              vmin=vmin, vmax=vmax, extent=(-0.5, GRID_COLS - 0.5, -0.5, GRID_ROWS - 0.5))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------------------
# K1
# ---------------------------------------------------------------------------
@task_plot(1)
def plot_task1():
    from task1.task1_gp import gp_posterior, log_marginal_likelihood, rbf_kernel

    coords = _grid_coords()
    n_cells = len(coords)
    field_cov = rbf_kernel(coords, coords, LAKE_ELL, LAKE_SIGNAL) + 1e-9 * np.eye(n_cells)

    def bloom(seed):  # same field as make_lake(seed)
        return np.random.default_rng(seed).multivariate_normal(
            np.zeros(n_cells), field_cov, method="cholesky")

    def noisy(values, seed):
        return values + np.sqrt(LAKE_NOISE) * np.random.default_rng(seed).normal(size=len(values))

    counts = [5, 10, 20, 40, 80, 170]

    # one field, nested random samples
    field = bloom(0)
    order = np.random.default_rng(7).permutation(n_cells)
    y = noisy(field[order], 1)
    maps = []
    for n in counts:
        mean, var = gp_posterior(coords[order[:n]], y[:n], coords, LAKE_ELL, LAKE_SIGNAL, LAKE_NOISE)
        maps.append((n, order[:n], np.asarray(mean, float),
                     np.sqrt(np.maximum(np.asarray(var, float), 0))))
    _task1_maps(field, maps)

    # likelihood curve per sample count, over N_FIELDS fields
    ells = np.linspace(5, 200, 196)  # 1 m steps
    curves = {n: [] for n in counts}
    fitted = {n: [] for n in counts}
    rng = np.random.default_rng(3)
    for s in range(N_FIELDS):
        perm = rng.permutation(n_cells)
        y = noisy(bloom(s)[perm], 100 + s)
        for n in counts:
            lml = np.array([log_marginal_likelihood(coords[perm[:n]], y[:n], e, LAKE_SIGNAL,
                                                    LAKE_NOISE) for e in ells])
            curves[n].append(lml - lml.max())  # 0 at the peak
            fitted[n].append(ells[int(np.argmax(lml))])
    _task1_lml(counts, ells, curves, fitted)


def _task1_maps(field, maps):
    """Top row: posterior mean (viridis); bottom row: posterior σ (Blues)."""
    lo, hi = field.min(), field.max()
    fig, axes = plt.subplots(2, len(maps) + 1, figsize=(19, 4.6),
                             gridspec_kw={"hspace": 0.28, "wspace": 0.05})
    _grid_map(axes[0, 0], field, FIELD_CMAP, lo, hi)
    axes[0, 0].set_title("true field", fontsize=10.5)
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "bottom row:\nuncertainty σ\n(dark = unsure)", ha="center",
                    va="center", color=MUTED, fontsize=10, transform=axes[1, 0].transAxes)
    for j, (n, idx, mean, sd) in enumerate(maps, start=1):
        rmse = np.sqrt(np.mean((mean - field) ** 2))
        _grid_map(axes[0, j], mean, FIELD_CMAP, lo, hi)
        if n < field.size:
            r, c = np.divmod(idx, GRID_COLS)
            axes[0, j].scatter(c, r, s=12, c="white", edgecolors=INK, linewidths=0.5, zorder=3)
        axes[0, j].set_title(f"{n} samples · RMSE {rmse:.2f}", fontsize=10.5)
        _grid_map(axes[1, j], sd, "Blues", 0, 1)
        axes[1, j].set_title(f"mean σ {sd.mean():.2f}", fontsize=10, color=MUTED)
    for row, label in ((0, "bloom"), (1, "σ")):
        fig.colorbar(axes[row, 1].images[0], ax=list(axes[row, :]), fraction=0.012,
                     pad=0.01).set_label(label, color=MUTED)
    fig.suptitle("GP reconstruction", fontsize=14, fontweight="bold", color=INK)
    _save(fig, "task1a_gp_maps.png")


def _task1_lml(counts, ells, curves, fitted):
    """Left: mean likelihood curve per sample count.  Right: best-fit ℓ per sample count."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"wspace": 0.28})
    for color, n in zip(MAROON_RAMP, counts):
        m = np.mean(curves[n], axis=0)
        k = int(np.argmax(m))
        ax1.plot(ells, m, color=color, label=f"{n} samples")
        ax1.plot(ells[k], m[k], "o", color=color, markeredgecolor="white",
                 markeredgewidth=1.5, markersize=8, zorder=4)
    ax1.set(xlim=(0, 100), ylim=(-20, 2.2), xlabel="length-scale ℓ (m)",
            ylabel="log-likelihood minus its peak",
            title=f"Log-likelihood vs length-scale (mean of {N_FIELDS} lakes)")
    ax1.axvline(LAKE_ELL, color=WARM_GRAY, ls="--", lw=1.2)
    ax1.text(LAKE_ELL - 1, 0.5, "true 40 m", color=MUTED, fontsize=9.5, ha="right", va="bottom")
    ax1.legend(loc="upper right")

    q25, med, q75 = np.percentile([fitted[n] for n in counts], [25, 50, 75], axis=1)
    ax2.fill_between(counts, q25, q75, color=GOLD, alpha=0.7, lw=0, label="middle 50% of lakes")
    ax2.plot(counts, med, "o-", color=MAROON, label="median best ℓ")
    ax2.axhline(LAKE_ELL, color=WARM_GRAY, ls="--", lw=1.2)
    ax2.text(counts[1], LAKE_ELL - 0.4, "true 40 m", color=MUTED, fontsize=9.5, va="top")
    for n, m in zip(counts, med):
        ax2.annotate(f"{m:.0f}", (n, m), xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=9.5, color=INK)
    ax2.set_xscale("log")
    ax2.set_xticks(counts, [str(c) for c in counts])
    ax2.minorticks_off()
    ax2.set(xlabel="number of samples", ylabel="best-fit length-scale (m)",
            title="Best-fit length-scale vs number of samples")
    ax2.legend(loc="upper right")
    _save(fig, "task1b_lml_lengthscale.png")


# ---------------------------------------------------------------------------
# K2
# ---------------------------------------------------------------------------
@task_plot(2)
def plot_task2():
    from task2.task2_info import mutual_information, rbf_cov, submodularity_experiment

    cov = rbf_cov(_grid_coords(), lengthscale=LAKE_ELL, signal_var=LAKE_SIGNAL,
                  noise_var=LAKE_NOISE)
    everyone = np.arange(len(cov))

    def score(cells):  # MI(A; rest)
        a = np.asarray(sorted(cells), dtype=int)
        return float(mutual_information(cov, a, np.setdiff1d(everyone, a)))

    snaps = [0, 1, 2, 5, 10, 20]
    picked, maps = [], {}
    for k in range(max(snaps) + 1):
        base = score(picked)
        gain = np.array([np.nan if x in picked else score(picked + [int(x)]) - base
                         for x in everyone])
        if k in snaps:
            maps[k] = (list(picked), gain)
        picked.append(int(np.nanargmax(gain)))  # measure the most valuable cell next

    cmap = GAIN_CMAP.copy()
    cmap.set_bad(LINE)
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.4), gridspec_kw={"hspace": 0.3, "wspace": 0.05})
    for ax, k in zip(axes.flat, snaps):
        chosen, gain = maps[k]
        _grid_map(ax, gain, cmap, 0, np.nanmax(maps[0][1]))
        if chosen:
            r, c = np.divmod(np.array(chosen), GRID_COLS)
            ax.scatter(c, r, s=30, c=INK, edgecolors="white", linewidths=1, zorder=3)
        ax.set_title(f"after {k} sample{'s' if k != 1 else ''} · best cell worth "
                     f"{np.nanmax(gain):.2f}", fontsize=10.5)
    fig.colorbar(axes[0, 0].images[0], ax=list(axes.flat), fraction=0.015, pad=0.01).set_label(
        "gain from measuring this cell next", color=MUTED)
    fig.suptitle("Marginal gain propagation for each cell", fontsize=14, fontweight="bold", color=INK)
    _save(fig, "task2_gain_maps.png")

    try:  # diminishing-returns check on a small 6x8 lake
        small = rbf_cov(_grid_coords(6, 8), lengthscale=LAKE_ELL, signal_var=LAKE_SIGNAL,
                        noise_var=LAKE_NOISE)
        res = submodularity_experiment(small, n_trials=200, rng=np.random.default_rng(0))
        print(f"task 2b: {res['violations']}/{res['n_trials']} diminishing-returns violations")
    except NotImplementedError as e:
        print(f"TODO (task 2b): {e}")


# ---------------------------------------------------------------------------
# K3
# ---------------------------------------------------------------------------
def _band(ax, x, samples, name, color, marker):
    """Mean line with a 95% CI band; ``samples`` has one row per x value."""
    s = np.asarray(samples, float)
    m = s.mean(axis=1)
    h = 1.96 * s.std(axis=1, ddof=1) / np.sqrt(s.shape[1])
    ax.fill_between(x, m - h, m + h, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, marker=marker, color=color, label=name, markeredgecolor="white",
            markeredgewidth=1.5)
    return m


def _rmse_vs_budget(base, lakes, planners, out_name=None,
                    budgets=(10, 20, 30, 40, 50, 60, 80, 100), ax=None):
    """Map error vs budget, mean and 95% CI over ``lakes``, one line per planner.

    ``planners``: ``(name, color, marker, plan_fn(budget))``.  Plans depend only on
    the covariance, so each is built once on ``base`` and scored on every lake.
    Draws into ``ax`` if given, otherwise saves its own figure as ``out_name``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 4.8))
    for name, color, marker, plan_fn in planners:
        rows = []
        for b in budgets:
            p = plan_fn(b)
            if not base.is_feasible(p.route, p.selected, b, base.dock, base.dock):
                print(f"WARNING: {name} plan at budget {b} is not feasible")
            rows.append([lk.rmse(p.selected, rng=np.random.default_rng(1000 + i))
                         for i, lk in enumerate(lakes)])
        m = _band(ax, budgets, rows, name, color, marker)
        ax.annotate(f"{name}  {m[-1]:.2f}", (budgets[-1], m[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.set_ylim(0, None)
    ax.set(xlabel="budget (moves)", ylabel="map error (RMSE)",
           title=f"Map error vs Budget over {len(lakes)} Lakes")
    ax.legend(loc="upper right")
    if out_name:
        _save(ax.figure, out_name)


# ---------------------------------------------------------------------------
# K3
# ---------------------------------------------------------------------------
@task_plot(3)
def plot_task3():
    from task3.lake import make_lake
    from task3.task3_planners import lawnmower_plan, myopic_plan

    base = make_lake(seed=0)
    _rmse_vs_budget(base, [make_lake(seed=s) for s in range(N_FIELDS)], [
        ("lawnmower", TEAL, "o", lambda b: lawnmower_plan(base, b)),
        ("myopic", MAROON, "o", lambda b: myopic_plan(base, b, base.dock, base.dock)),
    ], "task3_rmse_vs_budget.png")


# ---------------------------------------------------------------------------
# K4
# ---------------------------------------------------------------------------
def _single_planner(make_lake, run, out_name, budgets):
    """One planner: map error over the lakes."""
    name, color, marker, fn = run
    base = make_lake(seed=0)
    _, ax = plt.subplots(figsize=(8.5, 4.8))
    _rmse_vs_budget(base, [make_lake(seed=s) for s in range(N_FIELDS)],
                    [(name, color, marker, lambda b: fn(base, b))], budgets=budgets, ax=ax)
    ax.set_xticks(list(budgets))
    _save(ax.figure, out_name)


def _comparing():
    """True for ``run.py`` with no argument: the comparison replaces the single-planner charts."""
    # ponytail: run.py has no hook for the comparison, so read its argument here
    return sys.argv[1:] in ([], ["both"])


@task_plot("4a")
def plot_task4a():
    from task4.lake import make_lake
    from task4.task4a import exhaustive_grg

    if not _comparing():
        _single_planner(make_lake, ("exhaustive", MAROON, "o", lambda lk, b: exhaustive_grg(
            lk, b, lk.dock, lk.dock, depth=2)), "task4a_exhaustive.png",
            # ponytail: exponential, ~1.7x slower per 2 moves: 20 takes 12 s, 100 would never finish
            range(4, 21, 2))


@task_plot("4b")
def plot_task4b():
    from task4.lake import make_lake
    from task4.task4b import recursive_grg

    if _comparing():
        plot_task4_compare()
    else:
        _single_planner(make_lake, ("recursive", INK, "D", lambda lk, b: recursive_grg(
            lk, b, lk.dock, lk.dock)), "task4b_recursive.png",
            range(10, 101, 10))


@task_plot("4")
def plot_task4_compare():
    """Comparison charts (``run.py`` with no argument): baselines and 4b together."""
    from task3.task3_planners import lawnmower_plan, myopic_plan
    from task4.lake import make_lake
    from task4.task4b import recursive_grg

    base = make_lake(seed=0)
    dock = base.dock
    planners = [
        ("lawnmower", TEAL, "s", lambda b: lawnmower_plan(base, b)),
        ("myopic", MAROON, "o", lambda b: myopic_plan(base, b, dock, dock)),
        ("recursive", INK, "D", lambda b: recursive_grg(base, b, dock, dock)),
    ]
    _rmse_vs_budget(base, [make_lake(seed=s) for s in range(N_FIELDS)], planners,
                    "task4_rmse_vs_budget.png")

    # each route beside the map it reconstructs; the true bloom on the right
    b = 50
    lo, hi = base.true_field.min(), base.true_field.max()
    fig = plt.figure(figsize=(12.5, 8))
    gs = fig.add_gridspec(3, 3, wspace=0.06, hspace=0.45)
    dr, dc = divmod(int(dock), base.cols)
    for i, (name, color, _, plan_fn) in enumerate(planners):
        p = plan_fn(b)
        a_route, a_map = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
        visited = np.isin(np.arange(base.N), p.selected)
        _grid_map(a_route, visited, matplotlib.colors.ListedColormap([SAND, GOLD]), 0, 1)
        rows, cols = np.divmod(np.asarray(p.route, int), base.cols)
        a_route.plot(cols, rows, color=color, solid_capstyle="round")
        for ax in (a_route, a_map):
            ax.scatter([dc], [dr], s=70, marker="s", color=INK, zorder=5)
        a_route.set_title(f"{name}\n{len(p.selected)} cells · {p.cost:.0f} of {b} moves",
                          fontsize=10.5)
        sel = sorted(p.selected)
        mean, _ = base.posterior_mean_var(sel, base.sample(sel, rng=np.random.default_rng(1000)))
        _grid_map(a_map, mean, FIELD_CMAP, lo, hi)
        a_map.set_title(f"reconstructed bloom\nRMSE {base.rmse(sel, rng=np.random.default_rng(1000)):.2f}",
                        fontsize=10.5)
    a_true = fig.add_subplot(gs[1, 2])
    _grid_map(a_true, base.true_field, FIELD_CMAP, lo, hi)
    a_true.set_title("true bloom", fontsize=10.5)
    fig.colorbar(a_true.images[0], ax=a_true, orientation="horizontal", fraction=0.08, pad=0.06)
    fig.suptitle(f"Routes and reconstructed maps at budget {b}", x=0.125, ha="left",
                 fontweight="bold", fontsize=11.5)
    _save(fig, "task4_routes.png")
