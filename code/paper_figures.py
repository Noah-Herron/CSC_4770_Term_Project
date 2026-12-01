"""Figures and a results table for the paper, from experiment_results.jsonl.

  python paper_figures.py
  python paper_figures.py --containers 16 --base summa
  python paper_figures.py --leave-out summa,baseline      # time figures show only the close-together algorithms
  python paper_figures.py --stat both                      # mean set in paper_figures/mean, median in paper_figures/median

Titles are generic; algorithm names come from your data (legends and panel labels), so new
algorithms appear automatically. Writes to paper_figures/ (PDF for LaTeX, PNG for previews):

  fig_ladder                 mean time of every algorithm per matrix size (one container count), 95% CI
  fig_time_by_size           mean time against matrix size, a line per algorithm (all algorithms), one container count
  fig_runtime_vs_containers  mean time against container count, a line per algorithm, 95% CI band
  fig_run_stability          every run's time in run order, with the mean of neighbouring runs
  (--normalized adds fig_speedup, fig_scaling, fig_run_stability_relative and fig_breakdown_share)
  fig_distribution_matrix    box plots of every run: per matrix size, per container count, per algorithm
  fig_broadcast_by_size      broadcast time against message size, a line per container count (--broadcast)
  fig_distribution_broadcast box plots of broadcast runs per message size (--broadcast)
  fig_breakdown              where the time goes in seconds (distributing, waiting, computing, other)
  fig_communication          data sent over the network per run, and each worker's time outside computation
  fig_memory                 peak memory per run: the master and the most-loaded worker
  fig_workload               compute time of every worker for one matrix size (even bars = balanced work)
  fig_selection_strategies   adaptive vs "always use X" vs best-in-hindsight over all configurations,
                             plus how often adaptive was faster / equal / slower than each alternative
  fig_relative_to_adaptive   every alternative's time / the adaptive algorithm's time (above 1 = adaptive faster)
  fig_adaptive_heatmap       matrix size x containers grid of adaptive / best fixed time
  fig_adaptive_vs_best       every *_auto algorithm against the best of its fixed alternatives (same prefix)
  fig_adaptive_choices       which broadcast shape the *_auto algorithms picked, by broadcast size
  table_results              mean, 95% CI and runs for every algorithm x size x container count (.csv, .tex)

Method (state it in the paper): the first run of each configuration is dropped as warm-up
(--skip-first), 2-container runs are excluded (--exclude-containers), centre = mean (--stat median
to switch), uncertainty = 95% bootstrap confidence interval of that centre (2000 resamples, fixed seed).
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_results import (BCAST_ORDER, GRID, SERIES_ORDER, TEXT, TEXT_2, color_for, fmt, fmt_bytes,
                             fmt_tick, load, ordered, style_axes)

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "experiment_results.jsonl"
OUT = BASE_DIR / "paper_figures"
BOOTSTRAP = 2000
SEED = 7
# Container count is a magnitude, so one blue ramp (light -> dark), with markers as a second cue
CONTAINER_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
CONTAINER_MARKERS = ["o", "s", "^", "D"]
# Breakdown segments, in categorical slot order (adjacent pairs validated)
SEGMENTS = [("distribute", "Distributing tiles", "#257de0"), ("wait", "Waiting for data", "#f47230"),
            ("gemm", "Computing", "#00b894"), ("other", "Other (gather, overhead)", "#f2a600")]
REFERENCE_LINE = "#c2c2c2"
WIDTH = 7.0  # inches: full text width of a two-column paper


# DATA
def configurations(records, skip_first, exclude):
    """{(algorithm, dims tuple, containers): [records in run order]} after warm-up and exclusions."""
    groups = defaultdict(list)
    for index, r in sorted(enumerate(records), key=lambda item: (item[1].get("timestamp", ""), item[0])):
        if "dims" not in r or r.get("server_seconds") is None or r.get("family") == "broadcast":
            continue
        if r.get("num_containers") in exclude:
            continue
        groups[(r.get("algorithm", "baseline"), tuple(r["dims"]), r["num_containers"])].append(r)
    return {key: runs[skip_first:] for key, runs in groups.items() if len(runs) > skip_first}


def broadcast_configurations(records, skip_first, exclude):
    """{(algorithm, size_bytes, containers): [median seconds per run]} for broadcast runs."""
    groups = defaultdict(list)
    for index, r in sorted(enumerate(records), key=lambda item: (item[1].get("timestamp", ""), item[0])):
        if r.get("family") != "broadcast" or r.get("median_seconds") is None or not r.get("size_bytes"):
            continue
        if r.get("num_containers") in exclude:
            continue
        groups[(r.get("algorithm"), r["size_bytes"], r["num_containers"])].append(r["median_seconds"])
    return {key: values[skip_first:] for key, values in groups.items() if len(values) > skip_first}


def size_name(dims):
    x1, y1, _, y2 = dims
    return f"{x1}" if x1 == y1 == y2 else f"{x1}x{y1}@{y1}x{y2}"


def size_key(dims):
    return dims[0] * dims[1] * dims[3]


STAT = "mean"  # centre used in every figure and the table: "mean" or "median" (--stat)


def center(values, axis=None):
    return np.mean(values, axis=axis) if STAT == "mean" else np.median(values, axis=axis)


def median_ci(values, rng):
    """Centre (mean or median, per STAT) with a 95% bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(center(values)), float(values[0]), float(values[0])
    samples = center(rng.choice(values, size=(BOOTSTRAP, len(values))), axis=1)
    return float(center(values)), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def ratio_ci(top, bottom, rng):
    """Centre(top) / centre(bottom) with a bootstrap CI, resampling both independently."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    ratio = float(center(top) / center(bottom))
    if len(top) < 2 or len(bottom) < 2:
        return ratio, ratio, ratio
    a = center(rng.choice(top, size=(BOOTSTRAP, len(top))), axis=1)
    b = center(rng.choice(bottom, size=(BOOTSTRAP, len(bottom))), axis=1)
    return ratio, float(np.percentile(a / b, 2.5)), float(np.percentile(a / b, 97.5))


def times(runs):
    return [r["server_seconds"] for r in runs]


# FIGURE HELPERS
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42})
    return plt


def finish(fig, plt, name, legend_rows=1):
    fig.tight_layout(rect=(0, 0.05 * legend_rows + 0.04, 1, 1))
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


COLORS = {}  # algorithm -> color, assigned once from the whole dataset so it matches in every figure
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SHAPE_FALLBACK = {"flat": "#00b894", "binomial": "#f2a600", "knomial": "#ee7fac", "chain": "#008a17",
                  "auto": "#6a4ce2"}


def assign_colors(matrix_names, broadcast_names):
    """Known algorithms first (in SERIES_ORDER), then new ones alphabetically, one palette slot each.
    A broadcast algorithm bcast_<shape> reuses the color of summa2d_<shape> (same broadcast shape)."""
    COLORS.clear()
    names = ordered(set(matrix_names), SERIES_ORDER)
    for index, name in enumerate(names):
        COLORS[name] = PALETTE[index] if index < len(PALETTE) else TEXT_2
    if len(names) > len(PALETTE):
        print(f"  note: more than {len(PALETTE)} algorithms; {', '.join(names[len(PALETTE):])} drawn in gray. "
              f"Leave some out of the results file or the figures to keep colors distinct.")
    free = [c for c in PALETTE if c not in COLORS.values()]
    for name in sorted(set(broadcast_names)):
        twin = "summa2d_" + name.removeprefix("bcast_")
        COLORS[name] = COLORS.get(twin) or (free.pop(0) if free else SHAPE_FALLBACK.get(name.removeprefix("bcast_"), TEXT_2))


def algo_color(name):
    return COLORS.get(name, TEXT_2)


def shape_color(shape):
    """A broadcast shape gets the same color as its summa2d_<shape> algorithm in every figure."""
    return COLORS.get(f"summa2d_{shape}", SHAPE_FALLBACK.get(shape, TEXT_2))


def container_style(count, all_counts):
    index = sorted(all_counts).index(count)
    return CONTAINER_RAMP[index % len(CONTAINER_RAMP)], CONTAINER_MARKERS[index % len(CONTAINER_MARKERS)]


def log_time_axis(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    wide = high / max(low, 1e-12) > 1000  # more than 3 decades: one tick per decade, or labels collide
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,) if wide else (1, 2, 5)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))


# FIGURES
def panel_grid(plt, count, max_columns, panel_width, panel_height, sharey=False):
    columns = max(1, min(max_columns, count))
    rows = -(-count // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(panel_width * columns, panel_height * rows),
                             squeeze=False, sharey=sharey)
    flat = list(axes.flat)
    for ax in flat[count:]:
        ax.axis("off")
    return fig, flat[:count], rows


def save_figure(fig, plt, name, title, rows, legend_handles=None, legend_labels=None, legend_columns=None):
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=9)
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="lower center", frameon=False,
                   ncol=legend_columns or min(len(legend_labels), 6))
    legend_rows = 0 if not legend_handles else -(-len(legend_labels) // (legend_columns or 6))
    bottom = (0.03 + 0.045 * legend_rows) / max(1, rows) * 1.6 if legend_handles else 0.02
    top = 1 - 0.09 / max(1, rows) * 1.3
    fig.tight_layout(rect=(0, min(bottom, 0.25), 1, top))
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


def algorithm_legend(algorithms):
    from matplotlib.patches import Patch
    return [Patch(facecolor=algo_color(a), label=a) for a in algorithms], list(algorithms)


def container_legend(counts):
    from matplotlib.lines import Line2D
    handles = []
    for c in counts:
        color, marker = container_style(c, counts)
        handles.append(Line2D([], [], color=color, marker=marker, linewidth=1.5, markersize=4))
    return handles, [f"{c} containers" for c in counts]


def fig_ladder(groups, containers, plt, rng):
    """Grouped bars: x = matrix size, one bar per algorithm, at one container count."""
    keys = [k for k in groups if k[2] == containers]
    if not keys:
        print(f"  fig_ladder: no runs with {containers} containers, skipped")
        return
    algorithms = ordered({k[0] for k in keys}, SERIES_ORDER)
    sizes = sorted({k[1] for k in keys}, key=size_key)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    width = 0.8 / len(algorithms)
    for i, algorithm in enumerate(algorithms):
        xs, medians, low, high = [], [], [], []
        for j, dims in enumerate(sizes):
            runs = groups.get((algorithm, dims, containers))
            if runs:
                m, lo, hi = median_ci(times(runs), rng)
                xs.append(j - 0.4 + width * (i + 0.5))
                medians.append(m)
                low.append(m - lo)
                high.append(hi - m)
        ax.bar(xs, medians, width=width * 0.92, color=algo_color(algorithm),
               edgecolor="white", linewidth=0.6, zorder=2)
        ax.errorbar(xs, medians, yerr=[low, high], fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=1.5, zorder=3)
    ax.set_xticks(range(len(sizes)), [size_name(d) for d in sizes])
    style_axes(ax, "matrix size (n x n)", f"{STAT} server time")
    log_time_axis(ax)
    ax.grid(axis="x", visible=False)
    save_figure(fig, plt, "fig_ladder",
                f"Run time per algorithm, {containers} containers (bars: {STAT}; whiskers: 95% CI)", 1,
                *algorithm_legend(algorithms))


def fig_time_by_size(groups, containers, plt, rng, summary):
    """Median time against matrix size, a line per algorithm, at one container count (real times)."""
    keys = [k for k in groups if k[2] == containers]
    if not keys:
        print(f"  fig_time_by_size: no runs with {containers} containers, skipped")
        return
    algorithms = ordered({k[0] for k in keys}, SERIES_ORDER)
    sizes = sorted({k[1] for k in keys}, key=size_key)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.9))
    lows, highs = [], []
    for algorithm in algorithms:
        points = [(sizes.index(d),) + median_ci(times(groups[(algorithm, d, containers)]), rng)
                  for d in sizes if (algorithm, d, containers) in groups]
        if not points:
            continue
        xs, med, lo, hi = zip(*points)
        color = algo_color(algorithm)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0, zorder=1)
        ax.plot(xs, med, color=color, linewidth=1.7, marker="o", markersize=3.5, zorder=2)
        lows.extend(lo)
        highs.extend(hi)
        for i, m in zip(xs, med):
            summary.append(f"time {algorithm}, {size_name(sizes[i])}, {containers} containers: {fmt(m)}")
    ax.set_xticks(range(len(sizes)), [size_name(d) for d in sizes])
    style_axes(ax, "matrix size (n x n)", f"{STAT} server time")
    if max(highs) / max(min(lows), 1e-12) > 20:
        log_time_axis(ax)
    else:
        from matplotlib.ticker import FuncFormatter
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
    save_figure(fig, plt, "fig_time_by_size",
                f"Run time of every algorithm, {containers} containers (line: {STAT}; band: 95% CI)", 1,
                *algorithm_legend(algorithms), 3)


def fig_speedup(groups, base, plt, rng, summary):
    """Speed-up of every algorithm over a reference algorithm; one panel per container count."""
    if not any(k[0] == base for k in groups):
        print(f"  fig_speedup: reference algorithm '{base}' has no runs (choose one with --base), skipped")
        return
    counts = sorted({k[2] for k in groups if k[0] == base})
    algorithms = ordered({k[0] for k in groups if k[0] != base}, SERIES_ORDER)
    sizes = sorted({k[1] for k in groups if k[0] == base}, key=size_key)
    fig, axes, rows = panel_grid(plt, len(counts), 3, WIDTH / 3, 2.4, sharey=True)
    shown = set()
    for ax, c in zip(axes, counts):
        for algorithm in algorithms:
            points = []
            for dims in sizes:
                a, b = groups.get((base, dims, c)), groups.get((algorithm, dims, c))
                if a and b:
                    points.append((dims,) + ratio_ci(times(a), times(b), rng))
            if not points:
                continue
            shown.add(algorithm)
            ax.errorbar([sizes.index(p[0]) for p in points], [p[1] for p in points],
                        yerr=[[p[1] - p[2] for p in points], [p[3] - p[1] for p in points]],
                        color=algo_color(algorithm), marker="o", markersize=3, linewidth=1.5,
                        elinewidth=0.7, capsize=1.5)
            for p in points:
                summary.append(f"speed-up of {algorithm} over {base}, {size_name(p[0])}, {c} containers: "
                               f"{p[1]:.2f}x (95% CI {p[2]:.2f}-{p[3]:.2f})")
        ax.axhline(1, color=REFERENCE_LINE, linewidth=1, zorder=0)
        ax.set_xticks(range(len(sizes)), [size_name(d) for d in sizes])
        style_axes(ax, "matrix size (n x n)", f"{base} time / time" if ax is axes[0] else "")
        ax.set_ylim(bottom=0)
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_title(f"{c} containers", loc="left", color=TEXT)
    save_figure(fig, plt, "fig_speedup", f"Speed-up over the reference algorithm ({base}); 1 = same speed",
                rows, *algorithm_legend([a for a in algorithms if a in shown]))


def fig_scaling(groups, plt, rng, summary):
    """Each algorithm's speed-up from adding containers, relative to its own smallest container count."""
    sizes = sorted({k[1] for k in groups}, key=size_key)
    algorithms = ordered({k[0] for k in groups}, SERIES_ORDER)
    panels = [d for d in sizes if len({k[2] for k in groups if k[1] == d}) > 1]
    if not panels:
        print("  fig_scaling: needs at least two container counts per matrix size, skipped")
        return
    fig, axes, rows = panel_grid(plt, len(panels), 3, WIDTH / 3, 2.3, sharey=True)
    shown = set()
    top = 1.0
    for ax, dims in zip(axes, panels):
        counts_here = sorted({k[2] for k in groups if k[1] == dims})
        for algorithm in algorithms:
            counts = [c for c in counts_here if (algorithm, dims, c) in groups]
            if len(counts) < 2:
                continue
            first = times(groups[(algorithm, dims, counts[0])])
            points = [(c,) + ratio_ci(first, times(groups[(algorithm, dims, c)]), rng) for c in counts]
            shown.add(algorithm)
            top = max(top, max(p[3] for p in points))
            ax.errorbar([p[0] for p in points], [p[1] for p in points],
                        yerr=[[p[1] - p[2] for p in points], [p[3] - p[1] for p in points]],
                        color=algo_color(algorithm), marker="o", markersize=3, linewidth=1.5,
                        elinewidth=0.7, capsize=1.5)
            summary.append(f"scaling {algorithm}, {size_name(dims)}: " + ", ".join(
                f"{p[0]} containers {p[1]:.2f}x" for p in points) + f" (relative to {counts[0]} containers)")
        ax.axhline(1, color=REFERENCE_LINE, linewidth=1, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(counts_here, [str(c) for c in counts_here])
        style_axes(ax, "containers", "relative speed" if ax in axes[::3] else "")
        ax.set_title(f"{size_name(dims)} x {size_name(dims)}" if "x" not in size_name(dims) else size_name(dims),
                     loc="left", color=TEXT)
    for ax in axes:
        ax.set_ylim(0, top * 1.08)
    save_figure(fig, plt, "fig_scaling",
                "Scaling with container count (time at fewest containers / time; above 1 = faster)", rows,
                *algorithm_legend([a for a in algorithms if a in shown]))


def box_panels(fig_name, title, panels, panel_label, plt, max_columns, xlabel="containers"):
    """panels: {label: {(algorithm, containers): [seconds]}} -> grouped box plots, boxes side by side."""
    algorithms = ordered({a for lines in panels.values() for a, _ in lines}, SERIES_ORDER + [
        "bcast_flat", "bcast_binomial", "bcast_knomial", "bcast_chain", "bcast_auto"])
    run_order = ordered(set(algorithms), SERIES_ORDER + ["bcast_flat", "bcast_binomial", "bcast_knomial",
                                                         "bcast_chain", "bcast_auto"])
    # The whole row always fits the page width
    fig, axes, rows = panel_grid(plt, len(panels), max_columns, WIDTH / min(max_columns, len(panels)),
                                 2.3 if max_columns <= 3 else 2.5)
    for ax, (label, lines) in zip(axes, panels.items()):
        counts = sorted({c for _, c in lines})
        present = [a for a in algorithms if any((a, c) in lines for c in counts)]
        width = 0.8 / max(1, len(present))
        for i, algorithm in enumerate(present):
            data, positions = [], []
            for j, c in enumerate(counts):
                if (algorithm, c) in lines:
                    data.append(lines[(algorithm, c)])
                    positions.append(j - 0.4 + width * (i + 0.5))
            color = algo_color(algorithm)
            ax.boxplot(data, positions=positions, widths=width * 0.8, patch_artist=True, manage_ticks=False,
                       boxprops={"facecolor": color, "edgecolor": color, "linewidth": 0.8},
                       medianprops={"color": "white", "linewidth": 1.2},
                       showmeans=True, meanprops={"marker": "D", "markersize": 2.6, "markerfacecolor": "white",
                                                  "markeredgecolor": TEXT, "markeredgewidth": 0.5},
                       whiskerprops={"color": color, "linewidth": 0.8}, capprops={"color": color, "linewidth": 0.8},
                       flierprops={"marker": "o", "markersize": 1.8, "markerfacecolor": color,
                                   "markeredgecolor": color, "alpha": 0.6})
        ax.set_xticks(range(len(counts)), [str(c) for c in counts])
        style_axes(ax, xlabel, "time" if ax in axes[::max_columns] else "")
        values = [v for series in lines.values() for v in series]
        if max(values) / max(min(values), 1e-12) > 20:
            log_time_axis(ax)
        else:
            from matplotlib.ticker import FuncFormatter
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
        ax.grid(axis="x", visible=False)
        ax.set_title(panel_label(label), loc="left", color=TEXT)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=algo_color(a), label=a) for a in algorithms]
    save_figure(fig, plt, fig_name, title, rows, handles, algorithms)


def fig_distribution_matrix(groups, plt):
    panels = defaultdict(dict)
    for (algorithm, dims, c), runs in groups.items():
        panels[dims][(algorithm, c)] = times(runs)
    panels = {d: panels[d] for d in sorted(panels, key=size_key)}
    box_panels("fig_distribution_matrix",
               "Run time distribution per matrix size (box: middle 50% of runs; line: median; diamond: mean; dots: outliers)",
               panels, lambda d: f"{size_name(d)} x {size_name(d)}" if "x" not in size_name(d) else size_name(d),
               plt, 3)


def fig_distribution_broadcast(bcast_groups, plt):
    if not bcast_groups:
        print("  fig_distribution_broadcast: no broadcast runs in the results, skipped")
        return
    panels = defaultdict(dict)
    for (algorithm, size, c), values in bcast_groups.items():
        panels[size][(algorithm, c)] = values
    panels = {s: panels[s] for s in sorted(panels)}
    box_panels("fig_distribution_broadcast",
               "Broadcast time per message size (box: middle 50% of runs; line: median; diamond: mean; dots: outliers)",
               panels, lambda s: fmt_bytes(s), plt, min(5, len(panels)))


def breakdown(run):
    """Seconds spent distributing, waiting, computing (mean over workers) and other, for one run."""
    details = run.get("details") or {}
    workers = details.get("workers") or []
    if not workers:
        return None
    total = run["server_seconds"]
    distribute = details.get("distribute_seconds", 0.0)
    wait = float(np.mean([w["wait_seconds"] for w in workers]))
    gemm = float(np.mean([w["gemm_seconds"] for w in workers]))
    return {"distribute": distribute, "wait": wait, "gemm": gemm,
            "other": max(0.0, total - distribute - wait - gemm), "total": total}


def fig_breakdown_share(groups, containers, plt, summary):
    """Where the time goes, for every algorithm that records per-worker timings; one panel per algorithm."""
    algorithms = ordered({k[0] for k, runs in groups.items() if k[2] == containers and any(breakdown(r) for r in runs)},
                         SERIES_ORDER)
    if not algorithms:
        print(f"  fig_breakdown: no runs with per-worker timings at {containers} containers, skipped")
        return
    fig, axes, rows = panel_grid(plt, len(algorithms), 3, WIDTH / 3, 2.3, sharey=True)
    for ax, algorithm in zip(axes, algorithms):
        sizes = sorted({k[1] for k in groups if k[0] == algorithm and k[2] == containers}, key=size_key)
        shares = {}
        for dims in sizes:
            parts = [b for b in (breakdown(r) for r in groups[(algorithm, dims, containers)]) if b]
            if parts:
                # Mean share, so each bar's segments add up to exactly 100%
                shares[dims] = {s: float(np.mean([p[s] / p["total"] for p in parts])) for s, _, _ in SEGMENTS}
                summary.append(f"breakdown {algorithm}, {size_name(dims)}, {containers} containers: "
                               + ", ".join(f"{s} {shares[dims][s]:.0%}" for s, _, _ in SEGMENTS))
        bottoms = np.zeros(len(sizes))
        for segment, label, color in SEGMENTS:
            values = np.array([shares.get(d, {}).get(segment, 0.0) * 100 for d in sizes])
            ax.bar(range(len(sizes)), values, bottom=bottoms, color=color, label=label, width=0.7,
                   edgecolor="white", linewidth=1.0)
            bottoms += values
        ax.set_xticks(range(len(sizes)), [size_name(d) for d in sizes])
        style_axes(ax, "matrix size (n x n)", "share of server time (%)" if ax in axes[::3] else "")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.set_title(algorithm, loc="left", color=TEXT)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=color) for _, _, color in SEGMENTS]
    save_figure(fig, plt, "fig_breakdown_share", f"Where the time goes, {containers} containers (mean share over runs)",
                rows, handles, [label for _, label, _ in SEGMENTS], 4)


def adaptive_families(groups):
    """{adaptive algorithm: [fixed alternatives]}: every *_auto with the other algorithms of its prefix."""
    names = {k[0] for k in groups}
    families = {}
    for name in sorted(names):
        if name.endswith("_auto"):
            prefix = name[: -len("auto")]
            fixed = [n for n in names if n.startswith(prefix) and n != name]
            if fixed:
                families[name] = ordered(set(fixed), SERIES_ORDER)
    return families


def fig_adaptive_vs_best(groups, plt, rng, summary):
    families = adaptive_families(groups)
    if not families:
        print("  fig_adaptive_vs_best: needs an *_auto algorithm plus fixed alternatives with the same prefix "
              "(e.g. summa2d_auto with summa2d_binomial/chain) at the same sizes, skipped")
        return
    fig, axes, rows = panel_grid(plt, len(families), 2, WIDTH / 2, 2.5, sharey=True)
    all_counts = sorted({k[2] for k in groups})
    for ax, (adaptive, fixed) in zip(axes, families.items()):
        rows_here = []
        for (algorithm, dims, c), runs in groups.items():
            if algorithm != adaptive:
                continue
            options = {a: groups[(a, dims, c)] for a in fixed if (a, dims, c) in groups}
            if options:
                best = min(options, key=lambda a: center(times(options[a])))
                rows_here.append((dims, c, best) + ratio_ci(times(runs), times(options[best]), rng))
        if not rows_here:
            ax.axis("off")
            continue
        sizes = sorted({r[0] for r in rows_here}, key=size_key)
        counts = sorted({r[1] for r in rows_here})
        offset = 0.6 / max(1, len(counts))
        for i, c in enumerate(counts):
            color, marker = container_style(c, all_counts)
            mine = [r for r in rows_here if r[1] == c]
            ax.errorbar([sizes.index(r[0]) - 0.3 + offset * (i + 0.5) for r in mine], [r[3] for r in mine],
                        yerr=[[r[3] - r[4] for r in mine], [r[5] - r[3] for r in mine]],
                        fmt=marker, color=color, markersize=4, elinewidth=0.8, capsize=2)
        ax.axhline(1, color=REFERENCE_LINE, linewidth=1, zorder=0)
        ax.set_xticks(range(len(sizes)), [size_name(d) for d in sizes])
        style_axes(ax, "matrix size (n x n)", "adaptive time / best fixed time" if ax in axes[::2] else "")
        ax.set_title(f"{adaptive} vs best of {len(fixed)} fixed", loc="left", color=TEXT)
        within = sum(1 for r in rows_here if r[4] <= 1.0)
        summary.append(f"{adaptive} vs best fixed ({', '.join(fixed)}): not measurably slower (95% CI reaches 1) "
                       f"in {within}/{len(rows_here)} configurations; {STAT} ratio "
                       f"{center([r[3] for r in rows_here]):.2f}")
        for r in sorted(rows_here, key=lambda r: (size_key(r[0]), r[1])):
            summary.append(f"  {size_name(r[0])}, {r[1]} containers: best fixed {r[2]}, ratio {r[3]:.2f} "
                           f"(95% CI {r[4]:.2f}-{r[5]:.2f})")
    used_counts = sorted({k[2] for k in groups if k[0] in families})
    save_figure(fig, plt, "fig_adaptive_vs_best", "Adaptive selection vs the best fixed choice (1 = equal)", rows,
                *container_legend(used_counts))


def fig_adaptive_choices(groups, plt, summary):
    """Share of broadcasts given each shape, by broadcast size, for every *_auto algorithm that records picks."""
    buckets = [(0, 16 << 10, "<16K"), (16 << 10, 256 << 10, "16K-256K"), (256 << 10, 4 << 20, "256K-4M"),
               (4 << 20, float("inf"), ">=4M")]
    tally = defaultdict(Counter)  # (algorithm, receivers, bucket) -> shape counts
    for (algorithm, _, _), runs in groups.items():
        if not algorithm.endswith("_auto"):
            continue
        for r in runs:
            for pick in (r.get("details") or {}).get("broadcast_picks", []):
                label = next(name for low, high, name in buckets if low <= pick["bytes"] < high)
                tally[(algorithm, pick["receivers"], label)][pick["topology"]] += pick["count"]
    if not tally:
        print("  fig_adaptive_choices: no *_auto runs with broadcast_picks yet "
              "(they need the updated summa2d.py), skipped")
        return
    panels = sorted({k[:2] for k in tally})
    several = len({p[0] for p in panels}) > 1
    shapes = ordered({t for c in tally.values() for t in c}, BCAST_ORDER)
    fig, axes, rows = panel_grid(plt, len(panels), 3, WIDTH / 3, 2.2, sharey=True)
    for ax, (algorithm, receivers) in zip(axes, panels):
        labels = [name for _, _, name in buckets if (algorithm, receivers, name) in tally]
        bottoms = np.zeros(len(labels))
        for shape in shapes:
            values = np.array([100 * tally[(algorithm, receivers, b)][shape]
                               / max(1, sum(tally[(algorithm, receivers, b)].values())) for b in labels])
            ax.bar(range(len(labels)), values, bottom=bottoms, color=shape_color(shape), width=0.7,
                   edgecolor="white", linewidth=1.0)
            bottoms += values
        for b in labels:
            summary.append(f"choices {algorithm}, {receivers} receiver{'s' if receivers != 1 else ''}, {b}: "
                           + ", ".join(f"{t} {n}" for t, n in tally[(algorithm, receivers, b)].most_common()))
        ax.set_xticks(range(len(labels)), labels)
        style_axes(ax, "broadcast size", "share of broadcasts (%)" if ax in axes[::3] else "")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        name = f"{receivers} receiver{'s' if receivers != 1 else ''}"
        ax.set_title(f"{algorithm}, {name}" if several else name, loc="left", color=TEXT)
    from matplotlib.patches import Patch
    save_figure(fig, plt, "fig_adaptive_choices", "Broadcast shape chosen by adaptive selection", rows,
                [Patch(facecolor=shape_color(s)) for s in shapes], shapes)



# PAPER VERSIONS OF THE analyze_results.py CHARTS
def size_title(dims):
    name = size_name(dims)
    return f"{name} x {name}" if "x" not in name else name


def fig_runtime_vs_containers(groups, plt, rng):
    """Median time against container count, a line per algorithm, shaded 95% CI; a panel per matrix size."""
    sizes = sorted({k[1] for k in groups}, key=size_key)
    algorithms = ordered({k[0] for k in groups}, SERIES_ORDER)
    fig, axes, rows = panel_grid(plt, len(sizes), 3, WIDTH / 3, 2.3)
    for ax, dims in zip(axes, sizes):
        counts_here = sorted({k[2] for k in groups if k[1] == dims})
        lows = []
        highs = []
        for algorithm in algorithms:
            points = [(c,) + median_ci(times(groups[(algorithm, dims, c)]), rng)
                      for c in counts_here if (algorithm, dims, c) in groups]
            if not points:
                continue
            xs, med, lo, hi = zip(*points)
            color = algo_color(algorithm)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0, zorder=1)
            ax.plot(xs, med, color=color, linewidth=1.6, marker="o", markersize=3, zorder=2)
            lows.extend(lo)
            highs.extend(hi)
        ax.set_xscale("log", base=2)
        ax.set_xticks(counts_here, [str(c) for c in counts_here])
        style_axes(ax, "containers", f"{STAT} server time" if ax in axes[::3] else "")
        if max(highs) / max(min(lows), 1e-12) > 20:
            log_time_axis(ax)
        else:
            from matplotlib.ticker import FuncFormatter
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
        ax.set_title(size_title(dims), loc="left", color=TEXT)
    save_figure(fig, plt, "fig_runtime_vs_containers",
                f"Run time against container count (line: {STAT}; band: 95% CI)", rows,
                *algorithm_legend(algorithms))


def fig_run_stability_relative(groups, containers, plt, smooth=5):
    """Each run divided by its configuration's median, in run order, smoothed: drift and noise on one scale."""
    sizes = sorted({k[1] for k in groups if k[2] == containers}, key=size_key)
    if not sizes:
        print(f"  fig_run_stability: no runs with {containers} containers, skipped")
        return
    algorithms = ordered({k[0] for k in groups if k[2] == containers}, SERIES_ORDER)
    fig, axes, rows = panel_grid(plt, len(sizes), 3, WIDTH / 3, 2.1, sharey=True)
    highest = 1.2
    for ax, dims in zip(axes, sizes):
        for algorithm in algorithms:
            runs = groups.get((algorithm, dims, containers))
            if not runs or len(runs) < 3:
                continue
            values = np.array(times(runs))
            relative = values / center(values)
            window = min(smooth, len(relative))
            half = window // 2
            trend = [float(center(relative[max(0, i - half):i + half + 1])) for i in range(len(relative))]
            ax.plot(range(1, len(trend) + 1), trend, color=algo_color(algorithm), linewidth=1.4)
            highest = max(highest, max(trend))
        ax.axhline(1, color=REFERENCE_LINE, linewidth=1, zorder=0)
        style_axes(ax, "run", f"time / {STAT}" if ax in axes[::3] else "")
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_title(size_title(dims), loc="left", color=TEXT)
    for ax in axes:
        ax.set_ylim(max(0, 2 - highest * 1.05), highest * 1.05)
    save_figure(fig, plt, "fig_run_stability_relative",
                f"Run-to-run stability, {containers} containers ({STAT} of {smooth} neighbouring runs; 1 = typical run)",
                rows, *algorithm_legend(algorithms))


def fig_broadcast_by_size(bcast_groups, plt, rng):
    """Broadcast time against message size, a line per container count; a panel per broadcast algorithm."""
    if not bcast_groups:
        print("  fig_broadcast_by_size: no broadcast runs in the results, skipped")
        return
    algorithms = sorted({k[0] for k in bcast_groups})
    counts = sorted({k[2] for k in bcast_groups})
    fig, axes, rows = panel_grid(plt, len(algorithms), 2, WIDTH / min(2, len(algorithms)) if len(algorithms) > 1
                                 else WIDTH / 2, 2.9)
    for ax, algorithm in zip(axes, algorithms):
        sizes = sorted({k[1] for k in bcast_groups if k[0] == algorithm})
        for c in counts:
            points = [(b,) + median_ci(bcast_groups[(algorithm, b, c)], rng) for b in sizes
                      if (algorithm, b, c) in bcast_groups]
            if not points:
                continue
            xs, med, lo, hi = zip(*points)
            color, marker = container_style(c, counts)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.2, linewidth=0)
            ax.plot(xs, med, color=color, marker=marker, markersize=3.5, linewidth=1.6)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [fmt_bytes(b) for b in sizes])
        style_axes(ax, "message size", f"{STAT} time" if ax in axes[::2] else "")
        log_time_axis(ax)
        ax.set_title(algorithm, loc="left", color=TEXT)
    save_figure(fig, plt, "fig_broadcast_by_size", "Broadcast time against message size (band: 95% CI)", rows,
                *container_legend(counts))


def fig_run_stability(groups, containers, plt, smooth=5):
    """Every run's time in run order (faint), with the mean of neighbouring runs on top; real times."""
    sizes = sorted({k[1] for k in groups if k[2] == containers}, key=size_key)
    if not sizes:
        print(f"  fig_run_stability: no runs with {containers} containers, skipped")
        return
    algorithms = ordered({k[0] for k in groups if k[2] == containers}, SERIES_ORDER)
    fig, axes, rows = panel_grid(plt, len(sizes), 3, WIDTH / 3, 2.2)
    for ax, dims in zip(axes, sizes):
        values_here = []
        for algorithm in algorithms:
            runs = groups.get((algorithm, dims, containers))
            if not runs:
                continue
            values = np.array(times(runs))
            values_here.extend(values)
            xs = range(1, len(values) + 1)
            color = algo_color(algorithm)
            if len(values) > smooth > 1:
                half = smooth // 2
                trend = [float(center(values[max(0, i - half):i + half + 1])) for i in range(len(values))]
                ax.plot(xs, values, color=color, linewidth=0.7, alpha=0.25, zorder=1)
                ax.plot(xs, trend, color=color, linewidth=1.5, zorder=2)
            else:
                ax.plot(xs, values, color=color, linewidth=1.5, marker="o", markersize=2.5, zorder=2)
        style_axes(ax, "run", "server time" if ax in axes[::3] else "")
        if max(values_here) / max(min(values_here), 1e-12) > 20:
            log_time_axis(ax)
        else:
            from matplotlib.ticker import FuncFormatter
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_title(size_title(dims), loc="left", color=TEXT)
    save_figure(fig, plt, "fig_run_stability",
                f"Run time of every run, {containers} containers (line: {STAT} of {smooth} neighbouring runs; "
                f"faint: each run)", rows, *algorithm_legend(algorithms))


def fig_breakdown(groups, containers, plt, summary):
    """Where the time goes, in seconds: a panel per matrix size, a stacked bar per algorithm."""
    have = {k for k, runs in groups.items() if k[2] == containers and any(breakdown(r) for r in runs)}
    if not have:
        print(f"  fig_breakdown: no runs with per-worker timings at {containers} containers, skipped")
        return
    sizes = sorted({k[1] for k in have}, key=size_key)
    algorithms = ordered({k[0] for k in have}, SERIES_ORDER)
    fig, axes, rows = panel_grid(plt, len(sizes), 3, WIDTH / 3, 2.4)
    for ax, dims in zip(axes, sizes):
        present = [a for a in algorithms if (a, dims, containers) in have]
        bottoms = np.zeros(len(present))
        means = {}
        for a in present:
            parts = [b for b in (breakdown(r) for r in groups[(a, dims, containers)]) if b]
            # Mean seconds per segment, so the segments add up to the mean run time
            means[a] = {seg: float(np.mean([p[seg] for p in parts])) for seg, _, _ in SEGMENTS}
            summary.append(f"breakdown {a}, {size_name(dims)}, {containers} containers (mean s): "
                           + ", ".join(f"{seg} {means[a][seg]:.4f}" for seg, _, _ in SEGMENTS))
        for segment, label, color in SEGMENTS:
            values = np.array([means[a][segment] for a in present])
            ax.bar(range(len(present)), values, bottom=bottoms, color=color, width=0.65,
                   edgecolor="white", linewidth=1.0)
            bottoms += values
        ax.set_xticks(range(len(present)), [a.replace("summa2d_", "2d_") for a in present],
                      rotation=30, ha="right")
        style_axes(ax, "", "time per run" if ax in axes[::3] else "")
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
        ax.grid(axis="x", visible=False)
        ax.set_title(size_title(dims), loc="left", color=TEXT)
    from matplotlib.patches import Patch
    save_figure(fig, plt, "fig_breakdown", f"Where the time goes, {containers} containers (mean per run)",
                rows, [Patch(facecolor=c) for _, _, c in SEGMENTS], [l for _, l, _ in SEGMENTS], 4)


# COMMUNICATION, MEMORY AND WORKLOAD (from the per-run "metrics" the master and workers report)
def has_metrics(run):
    m = run.get("metrics")
    return bool(m and m.get("workers"))


def fmt_mb(value, _=None):
    if value <= 0:
        return "0"
    return f"{value * 1024:g} KB" if value < 1 else (f"{value:g} MB" if value < 1024 else f"{value / 1024:g} GB")


def per_run_lines(groups, containers, value_of, rng):
    """{algorithm: [(size index, centre, ci low, ci high)]} of value_of(run) over the runs of each size."""
    keys = [k for k, runs in groups.items() if k[2] == containers and any(has_metrics(r) for r in runs)]
    sizes = sorted({k[1] for k in keys}, key=size_key)
    lines = {}
    for algorithm in ordered({k[0] for k in keys}, SERIES_ORDER):
        points = []
        for i, dims in enumerate(sizes):
            values = [v for v in (value_of(r) for r in groups.get((algorithm, dims, containers), [])
                                  if has_metrics(r)) if v is not None]
            if values:
                points.append((i,) + median_ci(values, rng))
        if points:
            lines[algorithm] = points
    return sizes, lines


def draw_lines(ax, sizes, lines, ylabel, formatter):
    from matplotlib.ticker import FuncFormatter
    lows, highs = [], []
    for algorithm, points in lines.items():
        xs, med, lo, hi = zip(*points)
        color = algo_color(algorithm)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0, zorder=1)
        ax.plot(xs, med, color=color, linewidth=1.6, marker="o", markersize=3, zorder=2)
        lows.extend(v for v in lo if v > 0)
        highs.extend(hi)
    ax.set_xticks(range(len(sizes)), [size_name(d) for d in sizes])
    style_axes(ax, "matrix size (n x n)", ylabel)
    if lows and max(highs) / max(min(lows), 1e-12) > 20:
        from matplotlib.ticker import LogLocator
        ax.set_yscale("log")
        low, high = min(lows), max(highs)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,) if high / low > 100 else (1, 2, 5)))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    else:
        from matplotlib.ticker import MaxNLocator
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(formatter))


def total_mb_sent(run):
    m = run["metrics"]
    return ((m["master"].get("bytes_sent") or 0) + sum(w["bytes_sent"] for w in m["workers"])) / 2 ** 20


def mean_worker(field):
    return lambda run: float(np.mean([w[field] for w in run["metrics"]["workers"]]))


def max_worker(field):
    return lambda run: float(max(w[field] for w in run["metrics"]["workers"]))


def fig_communication(groups, containers, plt, rng, summary):
    """Left: data sent over the network per run (MB). Right: time each worker spends outside the
    matrix maths (communication, waiting, (de)serialising), in seconds."""
    sizes, sent = per_run_lines(groups, containers, total_mb_sent, rng)
    if not sent:
        print(f"  fig_communication: no runs with metrics at {containers} containers yet "
              "(they need the updated app.py/metrics.py), skipped")
        return
    _, other = per_run_lines(groups, containers, mean_worker("other_seconds"), rng)
    _, compute = per_run_lines(groups, containers, mean_worker("compute_seconds"), rng)
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    draw_lines(left, sizes, sent, "data sent per run", fmt_mb)
    left.set_title("Communication volume", loc="left", color=TEXT)
    draw_lines(right, sizes, other, "time per worker", fmt_tick)
    right.set_title("Time outside computation (per worker)", loc="left", color=TEXT)
    for algorithm, points in sent.items():
        for i, value, _, _ in points:
            summary.append(f"data sent {algorithm}, {size_name(sizes[i])}, {containers} containers: {fmt_mb(value)}")
    for algorithm, points in other.items():
        computing = {i: v for i, v, _, _ in compute.get(algorithm, [])}
        for i, value, _, _ in points:
            share = value / (value + computing[i]) if i in computing and value + computing[i] > 0 else None
            summary.append(f"time outside computation {algorithm}, {size_name(sizes[i])}, {containers} containers: "
                           f"{fmt(value)} per worker" + (f" ({share:.0%} of worker time)" if share is not None else ""))
    save_figure(fig, plt, "fig_communication",
                f"Communication overhead, {containers} containers ({STAT}; band: 95% CI)", 1,
                *algorithm_legend(list(sent)))


def fig_memory(groups, containers, plt, rng, summary):
    """Peak resident memory per run: the master (left) and the most-loaded worker (right), in MB."""
    sizes, master = per_run_lines(groups, containers,
                                  lambda r: r["metrics"]["master"].get("peak_rss_mb"), rng)
    if not master:
        print(f"  fig_memory: no runs with metrics at {containers} containers yet, skipped")
        return
    _, worker = per_run_lines(groups, containers, max_worker("peak_rss_mb"), rng)
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    draw_lines(left, sizes, master, "peak memory", fmt_mb)
    left.set_title("Master", loc="left", color=TEXT)
    draw_lines(right, sizes, worker, "peak memory", fmt_mb)
    right.set_title("Most-loaded worker", loc="left", color=TEXT)
    for label, lines in (("master", master), ("largest worker", worker)):
        for algorithm, points in lines.items():
            for i, value, _, _ in points:
                summary.append(f"peak memory {label} {algorithm}, {size_name(sizes[i])}, {containers} containers: "
                               f"{fmt_mb(value)}")
    save_figure(fig, plt, "fig_memory", f"Peak memory per run, {containers} containers ({STAT}; band: 95% CI)", 1,
                *algorithm_legend(list(master)))


def fig_workload(groups, containers, dims_choice, plt, summary):
    """Compute time of every worker (bars) for one matrix size; a panel per algorithm.
    Even bars = evenly distributed work."""
    keys = [k for k, runs in groups.items() if k[2] == containers and any(has_metrics(r) for r in runs)]
    if not keys:
        print(f"  fig_workload: no runs with metrics at {containers} containers yet, skipped")
        return
    sizes = sorted({k[1] for k in keys}, key=size_key)
    dims = next((d for d in sizes if size_name(d) == str(dims_choice)), sizes[-1]) if dims_choice else sizes[-1]
    algorithms = ordered({k[0] for k in keys if k[1] == dims}, SERIES_ORDER)
    fig, axes, rows = panel_grid(plt, len(algorithms), 3, WIDTH / 3, 2.2, sharey=True)
    tallest = 0.0
    for ax, algorithm in zip(axes, algorithms):
        per_rank_time, per_rank_flops = defaultdict(list), defaultdict(list)
        for r in groups[(algorithm, dims, containers)]:
            if has_metrics(r):
                for w in r["metrics"]["workers"]:
                    per_rank_time[w["rank"]].append(w["compute_seconds"])
                    per_rank_flops[w["rank"]].append(w["flops"])
        ranks = sorted(per_rank_time)
        values = [float(center(per_rank_time[k])) for k in ranks]
        ax.bar(range(len(ranks)), values, color=algo_color(algorithm), width=0.7, zorder=2)
        tallest = max(tallest, max(values))
        mean = float(np.mean(values))
        ax.axhline(mean, color=TEXT_2, linewidth=0.9, linestyle="--", zorder=3)
        ax.set_xticks(range(len(ranks)), [str(k + 1) for k in ranks])
        style_axes(ax, "worker", "compute time per run" if ax in axes[::3] else "")
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
        ax.grid(axis="x", visible=False)
        imbalance = max(values) / mean if mean > 0 else float("nan")
        flops = [float(np.mean(per_rank_flops[k])) for k in ranks]
        total = sum(flops)
        shares = [f / total for f in flops] if total else [0.0]
        ax.set_title(algorithm, loc="left", color=TEXT)
        # Work assigned (flops) vs time taken: equal flops with uneven bars means timing noise, not imbalance
        ax.text(0.98, 0.97, f"time max/mean {imbalance:.2f}\nwork per worker {min(shares):.1%}-{max(shares):.1%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=TEXT_2)
        summary.append(f"workload {algorithm}, {size_name(dims)}, {containers} containers: compute per worker "
                       + ", ".join(fmt(v) for v in values) + f"; max/mean {imbalance:.2f}; flop share per worker "
                       + ", ".join(f"{f / total:.0%}" for f in flops))
    for ax in axes:
        ax.set_ylim(0, tallest * 1.45)  # headroom for the in-panel note
    title = size_title(dims)
    save_figure(fig, plt, "fig_workload",
                f"Workload distribution: compute time of each worker, {title}, {containers} containers "
                f"(dashed: average)", rows)


# ADAPTIVE SELECTION vs THE ALTERNATIVES
FASTER, SLOWER, TIE = "#0aac23", "#dc3c3d", "#c2c2c2"  # status colors, always shown with a label
DIVERGING = ["#1b64be", "#84b9f3", "#efefef", "#f18a59", "#dc3c3d"]  # blue = adaptive faster, red = slower


def complete_cases(groups, adaptive, fixed):
    """(dims, containers) where the adaptive algorithm and every fixed alternative have runs."""
    cases = {(k[1], k[2]) for k in groups if k[0] == adaptive}
    return sorted((d, c) for d, c in cases if all((a, d, c) in groups for a in fixed))


def fig_relative_to_adaptive(groups, plt, rng, summary, include_all):
    """Every alternative's time divided by the adaptive algorithm's time; above 1 = adaptive is faster."""
    families = adaptive_families(groups)
    if not families:
        print("  fig_relative_to_adaptive: needs an *_auto algorithm and fixed alternatives, skipped")
        return
    for adaptive, fixed in families.items():
        others = fixed + ([a for a in ordered({k[0] for k in groups}, SERIES_ORDER)
                           if a not in fixed and a != adaptive] if include_all else [])
        counts = sorted({k[2] for k in groups if k[0] == adaptive})
        sizes = sorted({k[1] for k in groups if k[0] == adaptive}, key=size_key)
        fig, axes, rows = panel_grid(plt, len(counts), 3, WIDTH / 3, 2.4, sharey=True)
        shown, highest = set(), 1.0
        for ax, c in zip(axes, counts):
            for algorithm in others:
                points = []
                for dims in sizes:
                    a, b = groups.get((algorithm, dims, c)), groups.get((adaptive, dims, c))
                    if a and b:
                        points.append((dims,) + ratio_ci(times(a), times(b), rng))
                if not points:
                    continue
                shown.add(algorithm)
                highest = max(highest, max(p[3] for p in points))
                ax.errorbar([sizes.index(p[0]) for p in points], [p[1] for p in points],
                            yerr=[[p[1] - p[2] for p in points], [p[3] - p[1] for p in points]],
                            color=algo_color(algorithm), marker="o", markersize=3, linewidth=1.5,
                            elinewidth=0.7, capsize=1.5)
                for p in points:
                    summary.append(f"{algorithm} time / {adaptive} time, {size_name(p[0])}, {c} containers: "
                                   f"{p[1]:.2f} (95% CI {p[2]:.2f}-{p[3]:.2f})")
            ax.axhline(1, color=REFERENCE_LINE, linewidth=1.2, zorder=0)
            ax.set_xticks(range(len(sizes)), [size_name(d) for d in sizes])
            style_axes(ax, "matrix size (n x n)", f"time / {adaptive} time" if ax in axes[::3] else "")
            ax.set_title(f"{c} containers", loc="left", color=TEXT)
        for ax in axes:
            if highest > 3:
                ax.set_yscale("log")
                from matplotlib.ticker import FuncFormatter
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        name = "fig_relative_to_adaptive" if len(families) == 1 else f"fig_relative_to_{adaptive}"
        save_figure(fig, plt, name,
                    f"Each alternative relative to {adaptive} (above 1: {adaptive} is faster; whiskers: 95% CI)",
                    rows, *algorithm_legend([a for a in others if a in shown]))


def fig_selection_strategies(groups, plt, rng, summary):
    """Left: total cost of each strategy relative to the best fixed choice in hindsight.
    Right: per alternative, in how many configurations adaptive was measurably faster / equal / slower."""
    families = adaptive_families(groups)
    if not families:
        print("  fig_selection_strategies: needs an *_auto algorithm and fixed alternatives, skipped")
        return
    for adaptive, fixed in families.items():
        cases = complete_cases(groups, adaptive, fixed)
        if len(cases) < 2:
            print(f"  fig_selection_strategies: fewer than 2 configurations where {adaptive} and all of "
                  f"{', '.join(fixed)} ran, skipped")
            continue
        median = {(a, d, c): float(center(times(groups[(a, d, c)]))) for a in fixed + [adaptive] for d, c in cases}
        best = np.array([min(median[(a, d, c)] for a in fixed) for d, c in cases])
        strategies = {f"always {a}": np.array([median[(a, d, c)] for d, c in cases]) / best for a in fixed}
        strategies[adaptive] = np.array([median[(adaptive, d, c)] for d, c in cases]) / best
        strategies["best fixed in hindsight"] = np.ones(len(cases))

        def geo_mean_ci(ratios):
            logs = np.log(ratios)
            boots = np.exp(np.mean(rng.choice(logs, size=(BOOTSTRAP, len(logs))), axis=1))
            return float(np.exp(logs.mean())), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

        scores = {name: geo_mean_ci(r) for name, r in strategies.items()}
        order = sorted(scores, key=lambda n: scores[n][0], reverse=True)

        # Win / tie / loss of adaptive against each fixed alternative, per configuration (95% CI of the ratio)
        record = {}
        for a in fixed:
            wins = ties = losses = 0
            for d, c in cases:
                _, lo, hi = ratio_ci(times(groups[(adaptive, d, c)]), times(groups[(a, d, c)]), rng)
                if hi < 1:
                    wins += 1
                elif lo > 1:
                    losses += 1
                else:
                    ties += 1
            record[a] = (wins, ties, losses)

        fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 0.42 * max(len(order), len(fixed)) + 1.3),
                                          gridspec_kw={"width_ratios": [1.15, 1]})
        for i, name in enumerate(order):
            value, lo, hi = scores[name]
            color = algo_color(adaptive) if name == adaptive else (
                TEXT_2 if name.startswith("best fixed") else algo_color(name.removeprefix("always ")))
            left.barh(i, value - 1, left=1, color=color, height=0.6, zorder=2)
            left.errorbar(value, i, xerr=[[value - lo], [hi - value]], fmt="none", ecolor=TEXT, elinewidth=0.8,
                          capsize=2, zorder=3)
            left.text(max(value, hi) + 0.003, i, f"{value:.3f}", va="center", fontsize=7, color=TEXT)
            summary.append(f"strategy {name}: geometric mean {value:.3f}x the best fixed choice "
                           f"(95% CI {lo:.3f}-{hi:.3f}) over {len(cases)} configurations")
        left.set_yticks(range(len(order)), order)
        left.axvline(1, color=REFERENCE_LINE, linewidth=1.2, zorder=1)
        style_axes(left, "time relative to best fixed choice (geometric mean)", "")
        left.grid(axis="y", visible=False)
        left.set_xlim(left=min(0.98, min(s[1] for s in scores.values()) - 0.01),
                      right=max(s[2] for s in scores.values()) * 1.04)
        left.set_title(f"Strategies over {len(cases)} configurations (lower is better)", loc="left", color=TEXT)

        for i, a in enumerate(fixed):
            wins, ties, losses = record[a]
            start = 0
            for count, color in ((wins, FASTER), (ties, TIE), (losses, SLOWER)):
                if count:
                    right.barh(i, count, left=start, color=color, height=0.6, edgecolor="white", linewidth=1)
                    right.text(start + count / 2, i, str(count), ha="center", va="center", fontsize=7,
                               color="white" if color != TIE else TEXT)
                start += count
            summary.append(f"{adaptive} vs {a}: faster in {wins}, equal within noise in {ties}, slower in "
                           f"{losses} of {len(cases)} configurations (95% CI of the time ratio)")
        right.set_yticks(range(len(fixed)), [f"vs {a}" for a in fixed])
        right.set_xlim(0, len(cases))
        style_axes(right, "configurations", "")
        right.grid(axis="y", visible=False)
        right.set_title("Per configuration", loc="left", color=TEXT)
        from matplotlib.patches import Patch
        handles = [Patch(facecolor=FASTER), Patch(facecolor=TIE), Patch(facecolor=SLOWER)]
        labels = [f"{adaptive} faster", "equal within noise", f"{adaptive} slower"]
        name = "fig_selection_strategies" if len(families) == 1 else f"fig_selection_strategies_{adaptive}"
        save_figure(fig, plt, name, "How well does adaptive selection choose?", 1, handles, labels, 3)


def fig_adaptive_heatmap(groups, plt, rng, summary):
    """Matrix size x container count; cell = adaptive time / best fixed time. Blue: adaptive faster."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    families = adaptive_families(groups)
    if not families:
        print("  fig_adaptive_heatmap: needs an *_auto algorithm and fixed alternatives, skipped")
        return
    cmap = LinearSegmentedColormap.from_list("adaptive", DIVERGING)
    fig, axes, rows = panel_grid(plt, len(families), 2, WIDTH / 2, 2.6)
    image = None
    for ax, (adaptive, fixed) in zip(axes, families.items()):
        sizes = sorted({k[1] for k in groups if k[0] == adaptive}, key=size_key)
        counts = sorted({k[2] for k in groups if k[0] == adaptive})
        grid = np.full((len(sizes), len(counts)), np.nan)
        marks = {}
        for i, d in enumerate(sizes):
            for j, c in enumerate(counts):
                options = [a for a in fixed if (a, d, c) in groups]
                if (adaptive, d, c) not in groups or not options:
                    continue
                best = min(options, key=lambda a: center(times(groups[(a, d, c)])))
                ratio, lo, hi = ratio_ci(times(groups[(adaptive, d, c)]), times(groups[(best, d, c)]), rng)
                grid[i, j] = ratio
                marks[(i, j)] = "*" if (hi < 1 or lo > 1) else ""
        spread = max(0.05, float(np.nanmax(np.abs(np.log(grid[~np.isnan(grid)]))))) if np.any(~np.isnan(grid)) else 0.1
        norm = TwoSlopeNorm(vmin=np.exp(-spread), vcenter=1.0, vmax=np.exp(spread))
        image = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for (i, j), mark in marks.items():
            ax.text(j, i, f"{grid[i, j]:.2f}{mark}", ha="center", va="center", fontsize=7.5, color=TEXT)
        ax.set_xticks(range(len(counts)), [str(c) for c in counts])
        ax.set_yticks(range(len(sizes)), [size_name(d) for d in sizes])
        ax.set_xlabel("containers", color=TEXT_2)
        ax.set_ylabel("matrix size (n x n)", color=TEXT_2)
        ax.tick_params(colors=TEXT_2, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{adaptive} / best fixed  (* significant)", loc="left", color=TEXT)
        bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
        bar.set_label("below 1 (blue): adaptive faster", color=TEXT_2, fontsize=7)
        bar.ax.tick_params(labelsize=7, colors=TEXT_2)
        bar.outline.set_visible(False)
    save_figure(fig, plt, "fig_adaptive_heatmap",
                "Adaptive vs best fixed choice", rows)


# TABLE
def write_table(groups, rng):
    rows = []
    def order(key):
        algorithm, dims, c = key
        position = SERIES_ORDER.index(algorithm) if algorithm in SERIES_ORDER else len(SERIES_ORDER)
        return size_key(dims), c, position, algorithm

    for (algorithm, dims, c), runs in sorted(groups.items(), key=lambda kv: order(kv[0])):
        values = times(runs)
        m, lo, hi = median_ci(values, rng)
        q1, q3 = np.percentile(values, [25, 75])
        rows.append({"matrix": size_name(dims), "containers": c, "algorithm": algorithm, "runs": len(values),
                     f"{STAT}_s": m, "ci_low_s": lo, "ci_high_s": hi, "iqr_low_s": float(q1), "iqr_high_s": float(q3)})
    with open(OUT / "table_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def tex_escape(text):
        return str(text).replace("_", r"\_")

    lines = [r"\begin{tabular}{rrlrr}", r"\toprule",
             f"Matrix & Containers & Algorithm & Runs & {STAT.capitalize()} time [95\\% CI] \\\\", r"\midrule"]
    previous = None
    for r in rows:
        if previous is not None and (r["matrix"], r["containers"]) != previous:
            lines.append(r"\addlinespace")
        previous = (r["matrix"], r["containers"])
        lines.append(f"{r['matrix']} & {r['containers']} & {tex_escape(r['algorithm'])} & {r['runs']} & "
                     f"{fmt(r[f'{STAT}_s'])} [{fmt(r['ci_low_s'])}, {fmt(r['ci_high_s'])}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_results.tex").write_text("\n".join(lines).replace(" us", r" $\mu$s") + "\n")
    print("  table_results.csv / .tex (needs \\usepackage{booktabs})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--skip-first", type=int, default=1,
                        help="Warm-up runs dropped from the start of every configuration (default 1)")
    parser.add_argument("--exclude-containers", default="2", help="Comma list or 'none' (default: 2)")
    parser.add_argument("--containers", type=int,
                        help="Container count for fig_ladder, fig_time_by_size, fig_breakdown and "
                             "fig_run_stability (default: the largest)")
    parser.add_argument("--base", default="summa", help="Reference algorithm for fig_speedup (default: summa)")
    parser.add_argument("--compare-all", action="store_true",
                        help="fig_relative_to_adaptive: include every algorithm, not just the fixed alternatives")
    parser.add_argument("--normalized", action="store_true",
                        help="Also draw the normalised figures (fig_speedup, fig_scaling, fig_run_stability_relative, "
                             "fig_breakdown_share)")
    parser.add_argument("--broadcast", action="store_true",
                        help="Also draw the broadcast figures (fig_broadcast_by_size, fig_distribution_broadcast)")
    parser.add_argument("--workload-size", help="Matrix size for fig_workload, e.g. 5000 (default: the largest)")
    parser.add_argument("--stat", choices=("mean", "median", "both"), default="mean",
                        help="Centre used in every figure and the table (default: mean). 'both' writes a full "
                             "set for each into <out>/mean and <out>/median")
    parser.add_argument("--smooth", type=int, default=5, help="Runs per rolling average in fig_run_stability")
    parser.add_argument("--leave-out", default="",
                        help="Comma list of algorithms to leave out of the absolute-time figures (ladder, "
                             "runtime_vs_containers, distribution, run_stability), e.g. summa,baseline. "
                             "Comparison figures and the table keep them.")
    args = parser.parse_args()
    base_out = Path(args.out).resolve()
    if args.stat == "both":
        for stat in ("mean", "median"):
            print(f"\n=== {stat} ===")
            render(args, stat, base_out / stat)
    else:
        render(args, args.stat, base_out)


def render(args, stat, out_dir):
    """Every figure, the table and the numbers file, using `stat` as the centre, into out_dir."""
    global OUT, STAT
    STAT = stat
    OUT = out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    text = args.exclude_containers.strip().lower()
    exclude = set() if text in ("", "none") else {int(c) for c in text.split(",") if c.strip()}

    records = load(Path(args.results))
    groups = configurations(records, args.skip_first, exclude)
    bcast_groups = broadcast_configurations(records, args.skip_first, exclude)
    if not groups and not bcast_groups:
        raise SystemExit(f"No runs left in {args.results} after filtering.")
    rng = np.random.default_rng(SEED)
    print(f"{len(groups)} matrix and {len(bcast_groups)} broadcast configurations, "
          f"{sum(len(v) for v in groups.values()) + sum(len(v) for v in bcast_groups.values())} runs "
          f"(dropped first {args.skip_first} of each; excluded containers: {sorted(exclude) or 'none'})")

    assign_colors({k[0] for k in groups}, {k[0] for k in bcast_groups})
    plt = setup_matplotlib()
    summary = []
    print(f"Writing to {OUT}:")
    if groups:
        largest = args.containers or max(k[2] for k in groups)
        leave_out = {a.strip() for a in args.leave_out.split(",") if a.strip()}
        shown = {k: v for k, v in groups.items() if k[0] not in leave_out} or groups
        if leave_out:
            print(f"  (left out of the time figures: {', '.join(sorted(leave_out))})")
        fig_ladder(shown, largest, plt, rng)
        fig_time_by_size(groups, largest, plt, rng, summary)
        fig_runtime_vs_containers(shown, plt, rng)
        fig_distribution_matrix(shown, plt)
        fig_run_stability(shown, largest, plt, args.smooth)
        fig_breakdown(groups, largest, plt, summary)
        fig_communication(groups, largest, plt, rng, summary)
        fig_memory(groups, largest, plt, rng, summary)
        fig_workload(groups, largest, args.workload_size, plt, summary)
        if args.normalized:
            fig_speedup(groups, args.base, plt, rng, summary)
            fig_scaling(groups, plt, rng, summary)
            fig_run_stability_relative(shown, largest, plt, args.smooth)
            fig_breakdown_share(groups, largest, plt, [])
        fig_selection_strategies(groups, plt, rng, summary)
        fig_relative_to_adaptive(groups, plt, rng, summary, args.compare_all)
        fig_adaptive_heatmap(groups, plt, rng, summary)
        fig_adaptive_vs_best(groups, plt, rng, summary)
        fig_adaptive_choices(groups, plt, summary)
        write_table(groups, rng)
    if args.broadcast:
        fig_broadcast_by_size(bcast_groups, plt, rng)
        fig_distribution_broadcast(bcast_groups, plt)
    (OUT / "numbers_for_text.txt").write_text("\n".join(summary) + "\n")
    print("  numbers_for_text.txt (figures' numbers, to quote in the paper)")


if __name__ == "__main__":
    main()