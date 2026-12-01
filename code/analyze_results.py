"""Compare run times from your experiment results.

  python analyze_results.py                 # tables in the terminal, CSVs + charts in analysis/
  python analyze_results.py --no-charts
  python analyze_results.py --exclude-containers none     # include 2-container runs too
  python analyze_results.py --exclude-containers 2,4      # skip 2- and 4-container runs

By default runs that used 2 containers are skipped (the files are not changed).

1. Matrix algorithms: median server time per algorithm x matrix size x container count,
   and how summa2d_auto compares with the best fixed summa2d shape for each case.
2. Broadcast: each fixed topology's time per broadcast size and worker count, the best
   of them, and bcast_auto against that best (including what auto picked and why).
3. Charts of every run in order, one line per algorithm x container count
   (from experiment_results.jsonl): runs_broadcast.png has one row with a panel per
   broadcast size; runs_matrix.png has a panel per matrix size.

Reads experiment_results.jsonl and data/bcast_results.jsonl. Charts need matplotlib
(pip install matplotlib); without it you still get the tables and CSVs.
"""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MATRIX_FILE = BASE_DIR / "experiment_results.jsonl"
BCAST_FILE = BASE_DIR / "data" / "bcast_results.jsonl"
OUT_DIR = BASE_DIR / "analysis"
CLOSE = 0.05  # within 5% of the best counts as a tie
DEFAULT_EXCLUDE = "2"  # container counts left out of the analysis unless --exclude-containers says otherwise

# Fixed color per entity (never by rank), from the validated reference palette, in slot order
SERIES_ORDER = ["baseline", "summa", "kstream", "summa2d_flat", "summa2d_binomial", "summa2d_knomial",
                "summa2d_chain", "summa2d_auto"]
BCAST_ORDER = ["flat", "binomial", "knomial", "chain", "auto"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path):
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    pass  # a line cut off by a crash
    return records


def fmt(seconds):
    if seconds is None:
        return "-"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} us"
    return f"{seconds * 1e3:.1f} ms" if seconds < 1 else f"{seconds:.2f} s"


def fmt_tick(value, _=None):
    """Axis labels without needless decimals: 200 ms, 1.5 s, 2000 s."""
    if value <= 0:
        return "0"
    if value < 1e-3:
        return f"{value * 1e6:g} us"
    return f"{value * 1e3:g} ms" if value < 1 else f"{value:g} s"


def fmt_bytes(n):
    for unit, size in (("M", 1 << 20), ("K", 1 << 10)):
        if n >= size and n % size == 0:
            return f"{n // size}{unit}"
    return f"{n}B"


def dims_label(dims):
    x1, y1, _, y2 = dims
    return f"{x1}" if x1 == y1 == y2 else f"{x1}x{y1}@{y1}x{y2}"


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ordered(names, order):
    return [n for n in order if n in names] + sorted(n for n in names if n not in order)


def color_for(name, order):
    """Same entity, same color, in every chart."""
    return PALETTE[order.index(name) % len(PALETTE)] if name in order else TEXT_2


# 1. MATRIX ALGORITHMS
def analyze_matrix(records):
    runs = defaultdict(list)  # (algorithm, dims label, containers) -> server seconds
    picks = defaultdict(Counter)  # (dims label, containers) -> topology counts used by summa2d_auto
    for r in records:
        if "dims" not in r or r.get("server_seconds") is None or r.get("family") == "broadcast":
            continue
        algorithm = r.get("algorithm", "baseline")  # unlabeled lines are old baseline runs
        key = (dims_label(r["dims"]), r["num_containers"])
        runs[(algorithm,) + key].append(r["server_seconds"])
        if algorithm == "summa2d_auto" and r.get("details"):
            picks[key].update(r["details"].get("broadcasts_by_topology", {}))
    if not runs:
        print("No matrix results found.")
        return None

    rows = []
    for (algorithm, size, containers), values in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        rows.append({
            "algorithm": algorithm, "matrix": size, "containers": containers, "runs": len(values),
            "median_s": statistics.median(values), "mean_s": statistics.fmean(values),
            "min_s": min(values), "max_s": max(values),
            "stdev_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        })
    write_csv(OUT_DIR / "matrix_runtimes.csv", rows)

    median = {(r["algorithm"], r["matrix"], r["containers"]): r["median_s"] for r in rows}
    count = {(r["algorithm"], r["matrix"], r["containers"]): r["runs"] for r in rows}
    algorithms = ordered({r["algorithm"] for r in rows}, SERIES_ORDER)
    cases = sorted({(r["matrix"], r["containers"]) for r in rows},
                   key=lambda c: (int(c[0].split("x")[0]), c[1]))

    print("\n=== 1. Matrix algorithms: median server time (runs in brackets; * = fastest) ===")
    width = max(len(a) for a in algorithms) + 2
    print(f"{'matrix':>18} {'containers':>10}  " + "".join(f"{a:>{width}}" for a in algorithms))
    for size, containers in cases:
        values = {a: median.get((a, size, containers)) for a in algorithms}
        valid = {a: v for a, v in values.items() if v is not None}
        best = min(valid, key=valid.get)
        cells = ""
        for a in algorithms:
            if values[a] is None:
                cells += f"{'-':>{width}}"
            else:
                cells += f"{fmt(values[a]) + ('*' if a == best else ' ') + f'({count[(a, size, containers)]})':>{width}}"
        print(f"{size:>18} {containers:>10}  {cells}")

    # Wins per algorithm
    wins = Counter()
    for size, containers in cases:
        valid = {a: median[(a, size, containers)] for a in algorithms if (a, size, containers) in median}
        wins[min(valid, key=valid.get)] += 1
    print("\nFastest per case: " + ", ".join(f"{a} {wins[a]}" for a in algorithms if wins[a]))

    # summa2d_auto against the best fixed summa2d shape
    fixed = [a for a in algorithms if a.startswith("summa2d_") and a != "summa2d_auto"]
    comparison = []
    if "summa2d_auto" in algorithms and fixed:
        print("\n--- summa2d_auto vs the best fixed broadcast shape ---")
        print(f"{'matrix':>18} {'containers':>10}  {'best fixed':>18} {'time':>10} {'auto':>10} "
              f"{'auto/best':>9}  auto used")
        for size, containers in cases:
            auto = median.get(("summa2d_auto", size, containers))
            options = {a: median[(a, size, containers)] for a in fixed if (a, size, containers) in median}
            if auto is None or not options:
                continue
            best = min(options, key=options.get)
            ratio = auto / options[best]
            used = dict(picks.get((size, containers), {}))
            comparison.append({"matrix": size, "containers": containers, "best_fixed": best,
                               "best_fixed_s": options[best], "auto_s": auto, "auto_over_best": ratio,
                               "auto_broadcasts": json.dumps(used)})
            print(f"{size:>18} {containers:>10}  {best:>18} {fmt(options[best]):>10} {fmt(auto):>10} "
                  f"{ratio:>8.2f}x  {used or '-'}")
        if comparison:
            ratios = [c["auto_over_best"] for c in comparison]
            close = sum(1 for x in ratios if x <= 1 + CLOSE)
            print(f"auto within {CLOSE:.0%} of the best fixed shape in {close}/{len(ratios)} cases; "
                  f"median auto/best {statistics.median(ratios):.2f}x")
            write_csv(OUT_DIR / "summa2d_auto_vs_best.csv", comparison)
    return rows


def chart_matrix(rows, plt):
    sizes = sorted({r["matrix"] for r in rows}, key=lambda s: int(s.split("x")[0]))
    algorithms = ordered({r["algorithm"] for r in rows}, SERIES_ORDER)
    columns = min(3, len(sizes))
    lines = -(-len(sizes) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(5.2 * columns, 3.9 * lines), squeeze=False,
                             sharey=False)
    for index, size in enumerate(sizes):
        ax = axes[index // columns][index % columns]
        for a in algorithms:
            points = sorted((r["containers"], r["median_s"]) for r in rows
                            if r["algorithm"] == a and r["matrix"] == size)
            if points:
                xs, ys = zip(*points)
                ax.plot(xs, ys, color=color_for(a, SERIES_ORDER), linewidth=2, marker="o",
                        markersize=5, label=a)
        ax.set_title(f"{size} x {size}" if "x" not in size else size, color=TEXT, fontsize=11, loc="left")
        style_axes(ax, "containers", "median server time")
        containers = sorted({r["containers"] for r in rows if r["matrix"] == size})
        ax.set_xscale("log", base=2)
        ax.set_xticks(containers, [str(c) for c in containers])
        time_axis(ax)
    for index in range(len(sizes), lines * columns):
        axes[index // columns][index % columns].axis("off")
    add_legend(fig, axes)
    fig.suptitle("Matrix multiplication: run time by containers", color=TEXT, fontsize=13, x=0.01, ha="left")
    save(fig, plt, "matrix_runtimes.png")


# 2. BROADCAST
def analyze_broadcast(records):
    runs = defaultdict(list)  # (workers, bytes, requested topology) -> median seconds per run
    auto_picks = defaultdict(Counter)
    auto_sources = defaultdict(Counter)
    for r in records:
        if "requested_topology" not in r or r.get("median_seconds") is None:
            continue
        requested = r["requested_topology"]
        key = (r["num_workers"], r["size_bytes"])
        if requested == "chain" and r.get("requested_segment") not in (None, "auto", "default"):
            requested = f"chain seg={r['requested_segment']}"  # fixed segment sizes kept separate
        runs[key + (requested,)].append(r["median_seconds"])
        if requested == "auto":
            auto_picks[key][r["topology"] + (f" seg={fmt_bytes(r['segment_bytes'])}" if r.get("segments", 1) > 1 else "")] += 1
            source = (r.get("selection") or {}).get("source", "?")
            auto_sources[key]["table" if source == "table" else "model"] += 1
    if not runs:
        print("\nNo broadcast results found (data/bcast_results.jsonl).")
        return None

    rows, summary = [], []
    cases = sorted({k[:2] for k in runs})
    shapes = ordered({k[2] for k in runs}, BCAST_ORDER)
    for workers, size in cases:
        for shape in shapes:
            values = runs.get((workers, size, shape))
            if values:
                rows.append({"workers": workers, "size_bytes": size, "topology": shape, "runs": len(values),
                             "median_s": statistics.median(values), "min_s": min(values), "max_s": max(values)})
    write_csv(OUT_DIR / "broadcast_runtimes.csv", rows)
    median = {(r["workers"], r["size_bytes"], r["topology"]): r["median_s"] for r in rows}

    fixed = [s for s in shapes if s != "auto"]
    print("\n=== 2. Broadcast: median time per topology (* = best fixed) ===")
    width = max(len(s) for s in shapes) + 2
    print(f"{'workers':>7} {'size':>6}  " + "".join(f"{s:>{width}}" for s in shapes)
          + f"  {'auto/best':>9}  auto picked")
    for workers, size in cases:
        options = {s: median[(workers, size, s)] for s in fixed if (workers, size, s) in median}
        best = min(options, key=options.get) if options else None
        cells = ""
        for s in shapes:
            value = median.get((workers, size, s))
            cells += f"{'-' if value is None else fmt(value) + ('*' if s == best else ' '):>{width}}"
        auto = median.get((workers, size, "auto"))
        ratio = auto / options[best] if auto is not None and best else None
        picked = dict(auto_picks.get((workers, size), {}))
        print(f"{workers:>7} {fmt_bytes(size):>6}  {cells}  "
              f"{'-' if ratio is None else f'{ratio:.2f}x':>9}  {picked or '-'}")
        if best:
            summary.append({
                "workers": workers, "size_bytes": size, "best_fixed": best, "best_fixed_s": options[best],
                "auto_s": auto, "auto_over_best": ratio,
                "auto_picked": json.dumps(picked), "auto_source": json.dumps(dict(auto_sources.get((workers, size), {}))),
                "auto_picked_best": (max(picked, key=picked.get).split(" ")[0] == best.split(" ")[0]) if picked else None,
            })
    write_csv(OUT_DIR / "broadcast_auto_vs_best.csv", summary)

    judged = [s for s in summary if s["auto_s"] is not None]
    if judged:
        ratios = [s["auto_over_best"] for s in judged]
        same = sum(1 for s in judged if s["auto_picked_best"])
        close = sum(1 for x in ratios if x <= 1 + CLOSE)
        print(f"\nauto picked the best fixed topology in {same}/{len(judged)} cases, was within {CLOSE:.0%} "
              f"of the best in {close}/{len(judged)}; median auto/best {statistics.median(ratios):.2f}x")
        sources = sum((auto_sources[k] for k in auto_sources), Counter())
        print(f"auto's decisions came from: {dict(sources)}  (table = your measured sweep, model = cost model)")
        # Against always using one shape
        for shape in fixed:
            pairs = [(median[(w, b, "auto")], median[(w, b, shape)]) for w, b in cases
                     if (w, b, "auto") in median and (w, b, shape) in median]
            if pairs:
                print(f"  vs always {shape}: auto faster in {sum(1 for a, f in pairs if a < f)}/{len(pairs)}, "
                      f"total {fmt(sum(a for a, _ in pairs))} vs {fmt(sum(f for _, f in pairs))}")
    else:
        print("\nNo bcast_auto runs yet, so only the fixed topologies are compared.")
    return rows


def chart_broadcast(rows, plt):
    worker_counts = sorted({r["workers"] for r in rows})
    shapes = ordered({r["topology"] for r in rows}, BCAST_ORDER)
    columns = min(3, len(worker_counts))
    lines = -(-len(worker_counts) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(5.2 * columns, 3.9 * lines), squeeze=False)
    for index, workers in enumerate(worker_counts):
        ax = axes[index // columns][index % columns]
        for shape in shapes:
            points = sorted((r["size_bytes"], r["median_s"]) for r in rows
                            if r["workers"] == workers and r["topology"] == shape)
            if points:
                xs, ys = zip(*points)
                auto = shape == "auto"
                ax.plot(xs, ys, color=color_for(shape, BCAST_ORDER), linewidth=2.5 if auto else 2,
                        linestyle="--" if auto else "-", marker="D" if auto else "o", markersize=5,
                        label=shape, zorder=3 if auto else 2)
        ax.set_title(f"{workers} receiving worker(s)", color=TEXT, fontsize=11, loc="left")
        style_axes(ax, "broadcast size", "median time")
        sizes = sorted({r["size_bytes"] for r in rows if r["workers"] == workers})
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [fmt_bytes(s) for s in sizes])
        time_axis(ax)
    for index in range(len(worker_counts), lines * columns):
        axes[index // columns][index % columns].axis("off")
    add_legend(fig, axes)
    fig.suptitle("Broadcast: time per topology (auto dashed)", color=TEXT, fontsize=13, x=0.01, ha="left")
    save(fig, plt, "broadcast_runtimes.png")


# 3. EVERY RUN, IN ORDER
CONTAINER_STYLES = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]  # line style + marker per container count


def run_series(records):
    """{panel: {(algorithm, containers): [seconds of run 1, run 2, ...]}} in the order the runs happened.

    A panel is one workload size: a matrix shape for matrix algorithms, a message size for broadcasts.
    """
    panels = defaultdict(lambda: defaultdict(list))
    ordered_records = sorted(enumerate(records), key=lambda item: (item[1].get("timestamp", ""), item[0]))
    for _, r in ordered_records:
        algorithm = r.get("algorithm", "baseline")
        if "dims" in r and r.get("server_seconds") is not None:
            x1, y1, _, y2 = r["dims"]
            panel = (0, x1 * y1 * y2, f"{x1} x {x1} matrices" if x1 == y1 == y2 else f"{x1}x{y1} @ {y1}x{y2}")
            seconds = r["server_seconds"]
        elif r.get("size_bytes") and r.get("median_seconds") is not None:
            panel = (1, r["size_bytes"], f"broadcast {fmt_bytes(r['size_bytes'])}")
            seconds = r["median_seconds"]
        else:
            continue
        panels[panel][(algorithm, r.get("num_containers"))].append(seconds)
    return {key: panels[key] for key in sorted(panels)}


def rolling_median(values, window):
    """Median of each run and its neighbours (window runs wide, centered); shorter at the ends."""
    if window <= 1:
        return list(values)
    half = window // 2
    return [statistics.median(values[max(0, i - half):i + half + 1]) for i in range(len(values))]


def chart_runs(records, plt, smooth=5, skip_first=0):
    """Two images, one line per algorithm x container count, run by run:
    runs_broadcast.png (one row, a panel per broadcast size) and runs_matrix.png (a panel per matrix size).
    Colors (algorithm) and line styles (container count) are the same in both."""
    panels = run_series(records)
    if skip_first:
        panels = {key: {line: values[skip_first:] for line, values in lines.items() if len(values) > skip_first}
                  for key, lines in panels.items()}
        panels = {key: lines for key, lines in panels.items() if lines}
    if not panels:
        return
    every = {a for lines in panels.values() for a, _ in lines}
    run_order = ordered(every, SERIES_ORDER + ["bcast_flat", "bcast_binomial", "bcast_knomial",
                                               "bcast_chain", "bcast_auto"])
    containers = sorted({c for lines in panels.values() for _, c in lines if c is not None})
    style = {c: CONTAINER_STYLES[i % len(CONTAINER_STYLES)] for i, c in enumerate(containers)}

    for kind, name, title, max_columns in (
            (1, "runs_broadcast.png", "Broadcast: time of every run, by algorithm and container count", 5),
            (0, "runs_matrix.png", "Matrix multiplication: time of every run, by algorithm and container count", 3)):
        chosen = {key: lines for key, lines in panels.items() if key[0] == kind}
        if chosen:
            if smooth > 1:
                title += f" (lines: median of {smooth} neighbouring runs; faint: each run)"
            _runs_figure(chosen, plt, run_order, style, title, name, max_columns, smooth)


def _runs_figure(panels, plt, run_order, style, title, name, max_columns, smooth):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    columns = min(max_columns, len(panels))
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.3 * columns, 3.9 * rows), squeeze=False)
    present, counts = set(), set()
    for index, ((_, _, panel_title), lines) in enumerate(panels.items()):
        ax = axes[index // columns][index % columns]
        for (algorithm, count), values in sorted(lines.items(),
                                                 key=lambda kv: (run_order.index(kv[0][0]), kv[0][1] or 0)):
            line_style, marker = style.get(count, ("-", "o"))
            color = color_for(algorithm, run_order)
            runs = range(1, len(values) + 1)
            if smooth > 1 and len(values) > smooth:
                # Every run, faint, so outliers stay visible; the trend on top
                ax.plot(runs, values, color=color, linewidth=0.8, alpha=0.22, zorder=1)
                ax.plot(runs, rolling_median(values, smooth), color=color, linestyle=line_style,
                        linewidth=2, zorder=2)
            else:
                ax.plot(runs, values, color=color, linestyle=line_style, linewidth=2, marker=marker,
                        markersize=6 if len(values) <= 20 else 0, zorder=2)
            present.add(algorithm)
            counts.add(count)
        ax.set_title(panel_title, color=TEXT, fontsize=11, loc="left")
        style_axes(ax, "run", "time")
        values = [v for series in lines.values() for v in series]
        if max(values) / max(min(values), 1e-12) > 20:
            time_axis(ax)  # log scale only when the lines are far apart
        else:
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for index in range(len(panels), rows * columns):
        axes[index // columns][index % columns].axis("off")

    # Legend: color = algorithm, line style + marker = container count
    algorithms = [a for a in run_order if a in present]
    count_list = [c for c in sorted(style) if c in counts]
    handles = [Line2D([], [], color=color_for(a, run_order), linewidth=2.5) for a in algorithms]
    handles += [Line2D([], [], color=TEXT_2, linestyle=style[c][0], linewidth=2,
                       marker=None if smooth > 1 else style[c][1]) for c in count_list]
    labels = algorithms + [f"{c} containers" for c in count_list]
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 8), frameon=False, fontsize=9,
               labelcolor=TEXT)
    fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.10 if rows == 1 else 0.06, 1, 0.92 if rows == 1 else 0.95))
    path = OUT_DIR / name
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"Chart: {path}")


# CHART HELPERS
def style_axes(ax, xlabel, ylabel):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)


def time_axis(ax):
    """Log time axis labelled '3 ms' instead of '3x10^-3'."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))


def add_legend(fig, axes):
    handles, labels = {}, []
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in handles:
                handles[label] = handle
                labels.append(label)
    fig.legend([handles[l] for l in labels], labels, loc="lower center", ncol=min(len(labels), 7),
               frameon=False, fontsize=9, labelcolor=TEXT)


def save(fig, plt, name):
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    path = OUT_DIR / name
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"Chart: {path}")


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix-results", default=str(MATRIX_FILE))
    parser.add_argument("--bcast-results", default=str(BCAST_FILE))
    parser.add_argument("--out", default=str(OUT_DIR), help="Folder for CSVs and charts")
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--smooth", type=int, default=5,
                        help="Run charts: draw the median of this many neighbouring runs over faint raw runs "
                             "(default 5; 1 = plain lines)")
    parser.add_argument("--skip-first", type=int, default=0,
                        help="Run charts: leave out the first N runs of each line, e.g. warm-up outliers (default 0)")
    parser.add_argument("--exclude-containers", default=DEFAULT_EXCLUDE,
                        help=f"Container counts to leave out, comma list or 'none' (default: {DEFAULT_EXCLUDE})")
    args = parser.parse_args()
    OUT_DIR = Path(args.out).resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    text = args.exclude_containers.strip().lower()
    try:
        exclude = set() if text in ("", "none") else {int(c) for c in text.split(",") if c.strip()}
    except ValueError:
        parser.error(f"--exclude-containers takes numbers like 2 or 2,4 (or none), got '{args.exclude_containers}'")

    def keep(records, field, name):
        kept = [r for r in records if r.get(field) not in exclude]
        if len(kept) < len(records):
            print(f"{name}: skipping {len(records) - len(kept)} run(s) with "
                  f"{', '.join(map(str, sorted(exclude)))} container(s)")
        return kept

    experiment_records = keep(load(Path(args.matrix_results)), "num_containers", "Matrix results")
    matrix_rows = analyze_matrix(experiment_records)
    # A broadcast to N workers uses N containers
    bcast_rows = analyze_broadcast(keep(load(Path(args.bcast_results)), "num_workers", "Broadcast results"))

    if not args.no_charts and (experiment_records or bcast_rows):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("\nmatplotlib is not installed, so no charts (pip install matplotlib).")
            return
        print()
        chart_runs(experiment_records, plt, args.smooth, args.skip_first)  # every run, line per algorithm x containers
        if matrix_rows:
            chart_matrix(matrix_rows, plt)
        if bcast_rows and len({r["topology"] for r in bcast_rows}) > 1:
            chart_broadcast(bcast_rows, plt)  # only useful when several topologies were measured
    print(f"CSVs in {OUT_DIR}")


if __name__ == "__main__":
    main()