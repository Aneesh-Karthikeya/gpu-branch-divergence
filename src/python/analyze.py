"""Analyse benchmark CSVs: calibrate the adaptive threshold, evaluate it, draw graphs, write a summary.

    python src/python/analyze.py              # full analysis -> results/graphs/*.png, results/summary.md
    python src/python/analyze.py --calibrate  # only fit T on the training split -> results/calibration.json

Train/test protocol: the adaptive threshold T is fitted only on the TRAINING split (1920x1080 work sweep)
and evaluated on the held-out TEST split (all other image sizes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "graphs"
CALIBRATION = ROOT / "results" / "calibration.json"
SUMMARY = ROOT / "results" / "summary.md"
TRAIN_SIZE = (1920, 1080)
DISTS = ["random", "skewed", "clustered"]
COLORS = {"random": "#2a6fdb", "skewed": "#e07b00", "clustered": "#2e9e5b"}
REQUIRED = {"width", "height", "pixels", "distribution", "work", "direct_ms", "batch_ms", "paths_per_warp"}


def load(raw: Path = RAW) -> pd.DataFrame:
    """All current-schema benchmark rows with both direct and batch timings, plus derived columns."""
    frames = []
    for path in sorted(raw.glob("*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # unreadable file: report and continue
            print(f"Skipping {path.name}: {exc}", file=sys.stderr)
            continue
        if REQUIRED.issubset(df.columns):
            frames.append(df)
        else:
            print(f"Skipping {path.name}: older CSV schema (re-run the benchmark)", file=sys.stderr)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    data = data[(data["direct_ms"] > 0) & (data["batch_ms"] > 0)].copy()
    return add_derived(data)


def add_derived(data: pd.DataFrame) -> pd.DataFrame:
    data["size"] = data["width"].astype(str) + "x" + data["height"].astype(str)
    data["speedup"] = data["direct_ms"] / data["batch_ms"]          # > 1: batch faster
    data["oracle"] = (data["batch_ms"] < data["direct_ms"]).map({True: "batch", False: "direct"})
    data["oracle_ms"] = data[["direct_ms", "batch_ms"]].min(axis=1)
    data["score"] = (data["paths_per_warp"] - 1.0) * data["work"]   # adaptive policy feature
    data["mpix_per_s_direct"] = data["pixels"] / data["direct_ms"] / 1e3
    data["mpix_per_s_batch"] = data["pixels"] / data["batch_ms"] / 1e3
    data["split"] = [("train" if (w, h) == TRAIN_SIZE else "test") for w, h in zip(data["width"], data["height"])]
    return data.sort_values(["distribution", "pixels", "work"]).reset_index(drop=True)


def regret(data: pd.DataFrame, threshold: float) -> pd.Series:
    """Time of the method chosen by rule `score > T` divided by the best possible time (1.0 = optimal)."""
    chosen = data["batch_ms"].where(data["score"] > threshold, data["direct_ms"])
    return chosen / data["oracle_ms"]


def calibrate(train: pd.DataFrame) -> dict:
    """Fit T minimising mean regret on training rows; ties broken by the widest margin (midpoint)."""
    scores = sorted(train["score"].unique())
    candidates = [scores[0] - 1.0] + [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1.0]
    results = [(regret(train, t).mean(), t) for t in candidates]
    best = min(r for r, _ in results)
    tied = [t for r, t in results if r <= best + 1e-12]
    t = tied[len(tied) // 2]
    return {"threshold": round(float(t), 3), "train_mean_regret": round(float(best), 4),
            "train_rows": int(len(train)), "train_size": f"{TRAIN_SIZE[0]}x{TRAIN_SIZE[1]}"}


def evaluate(rows: pd.DataFrame, threshold: float) -> dict:
    if rows.empty:
        return {}
    r = regret(rows, threshold)
    predicted = (rows["score"] > threshold).map({True: "batch", False: "direct"})
    out = {
        "rows": int(len(rows)),
        "accuracy": float((predicted == rows["oracle"]).mean()),
        "mean_regret": float(r.mean()),
        "worst_regret": float(r.max()),
        "always_direct_mean_regret": float((rows["direct_ms"] / rows["oracle_ms"]).mean()),
        "always_batch_mean_regret": float((rows["batch_ms"] / rows["oracle_ms"]).mean()),
    }
    if "adaptive_choice" in rows.columns:  # decisions actually taken by the executable
        out["exe_accuracy"] = float((rows["adaptive_choice"] == rows["oracle"]).mean())
    return out


# ------------------------------------------------------------------------------------------------ graphs

def _finish(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def plot_all(data: pd.DataFrame, threshold: float) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    train = data[data["split"] == "train"]
    dists = [d for d in DISTS if d in set(data["distribution"])]

    if not train.empty and train["work"].nunique() > 1:
        # 1. Speedup vs branch work (the crossover figure)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        for d in dists:
            g = train[train["distribution"] == d]
            ax.plot(g["work"].clip(lower=0.5), g["speedup"], marker="o", color=COLORS[d],
                    label=f"{d} (paths/warp {g['paths_per_warp'].mean():.2f})")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Branch work (refinement iterations per pixel; 0 plotted at 0.5)")
        ax.set_ylabel("Direct time / batch time")
        ax.set_title(f"Sort-then-batch speedup vs branch work ({TRAIN_SIZE[0]}x{TRAIN_SIZE[1]})\n> 1 means batch is faster")
        ax.legend(); ax.grid(alpha=0.3)
        _finish(fig, "speedup_vs_work.png"); made.append("speedup_vs_work.png")

        # 2. Divergence penalty: direct time relative to the divergence-free (clustered) run
        if "clustered" in dists:
            base = train[train["distribution"] == "clustered"].set_index("work")["direct_ms"]
            fig, ax = plt.subplots(figsize=(7, 4.2))
            for d in [x for x in dists if x != "clustered"]:
                g = train[train["distribution"] == d].set_index("work")
                pen = (g["direct_ms"] / base).dropna()
                ax.plot(pen.index.to_series().clip(lower=0.5), pen.values, marker="o", color=COLORS[d], label=d)
                ax.axhline(g["paths_per_warp"].mean(), color=COLORS[d], ls=":", lw=1.2)
            ax.axhline(1.0, color=COLORS["clustered"], ls="--", lw=1, label="clustered (no divergence)")
            ax.set_ylim(bottom=0.9)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Branch work (iterations)")
            ax.set_ylabel("Direct time / clustered direct time")
            ax.set_title("Measured divergence penalty of the direct kernel\n(dotted: sampled paths per warp)")
            ax.legend(); ax.grid(alpha=0.3)
            _finish(fig, "divergence_penalty.png"); made.append("divergence_penalty.png")

        # 3. Batch phase breakdown vs direct (random input)
        g = train[train["distribution"] == "random"]
        if not g.empty and {"classify_ms", "sort_ms", "process_ms"}.issubset(g.columns):
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            x = range(len(g))
            bottom = pd.Series(0.0, index=g.index)
            for col, color in (("classify_ms", "#9db8e8"), ("sort_ms", "#5a84c9"), ("process_ms", "#24467f")):
                ax.bar(x, g[col], bottom=bottom, color=color, width=0.6, label=col.replace("_ms", ""))
                bottom += g[col]
            ax.plot(list(x), g["direct_ms"], color="#c0392b", marker="D", label="direct (total)")
            ax.set_xticks(list(x), [str(w) for w in g["work"]])
            # Linear axis: on a log axis stacked segments are not proportional to their share.
            ax.set_xlabel("Branch work (iterations)")
            ax.set_ylabel("Time (ms)")
            ax.set_title("Where sort-then-batch time goes (random input, 1920x1080)")
            ax.legend(); ax.grid(alpha=0.3, axis="y")
            _finish(fig, "batch_breakdown.png"); made.append("batch_breakdown.png")

    # 4. Adaptive decision boundary: speedup vs policy score, all rows
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for d in dists:
        for split, marker in (("train", "o"), ("test", "^")):
            g = data[(data["distribution"] == d) & (data["split"] == split)]
            if not g.empty:
                ax.scatter(g["score"].clip(lower=0.5), g["speedup"], color=COLORS[d], marker=marker,
                           alpha=0.8, label=f"{d} ({split})")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(max(threshold, 0.5), color="black", ls=":", lw=1.2, label=f"T = {threshold:g}")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel("Policy score (paths/warp - 1) x work   (0 plotted at 0.5)")
    ax.set_ylabel("Direct / batch time")
    ax.set_title("Adaptive policy: choose batch when score > T")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    _finish(fig, "adaptive_decision.png"); made.append("adaptive_decision.png")

    # 5. Size scaling at the lowest and highest work levels present in the test split
    test = data[data["split"] == "test"]
    if not test.empty:
        works = sorted(test["work"].unique())
        shown = [works[0], works[-1]] if len(works) > 1 else works
        fig, axes = plt.subplots(1, len(shown), figsize=(6 * len(shown), 4.2), squeeze=False)
        for ax, w in zip(axes[0], shown):
            for d in dists:
                g = data[(data["distribution"] == d) & (data["work"] == w)].sort_values("pixels")
                ax.plot(g["pixels"] / 1e6, g["direct_ms"], marker="o", color=COLORS[d], label=f"direct ({d})")
                ax.plot(g["pixels"] / 1e6, g["batch_ms"], marker="s", ls="--", color=COLORS[d], label=f"batch ({d})")
            ax.set_xscale("log"); ax.set_yscale("log")
            sizes = data[["pixels", "size"]].drop_duplicates().sort_values("pixels")
            ax.set_xticks(sizes["pixels"] / 1e6, sizes["size"], rotation=20, fontsize=8)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Image size (log scale)"); ax.set_ylabel("Median time (ms)")
            ax.set_title(f"Scaling with image size, work = {w}")
            ax.legend(fontsize=7); ax.grid(alpha=0.3)
        _finish(fig, "size_scaling.png"); made.append("size_scaling.png")
    return made


# ------------------------------------------------------------------------------------------------ report

def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(data: pd.DataFrame, cal: dict, ev_train: dict, ev_test: dict, graphs: list[str]) -> None:
    first = data.iloc[0]
    meta = (f"GPU: {first.get('gpu', '?')} (CC {first.get('compute_capability', '?')}), "
            f"CUDA driver {first.get('cuda_driver', '?')}, runtime {first.get('cuda_runtime', '?')}, "
            f"{int(first.get('repetitions', 0))} timed repetitions per case (median reported), seed {first.get('seed', '?')}.")
    sweep = data[data["split"] == "train"][["distribution", "work", "paths_per_warp", "direct_ms", "batch_ms",
                                            "classify_ms", "sort_ms", "process_ms", "speedup", "oracle"]]
    test = data[data["split"] == "test"][["distribution", "size", "work", "direct_ms", "batch_ms", "speedup",
                                          "oracle", "adaptive_choice"]]
    preds = data.groupby("distribution")[["entropy", "warp_mixed_fraction", "paths_per_warp"]].mean().reset_index()

    def ev_lines(name, ev):
        if not ev:
            return f"- {name}: no rows"
        return (f"- {name}: {ev['rows']} cases, accuracy {ev['accuracy']:.1%}, mean regret {ev['mean_regret']:.3f}x, "
                f"worst regret {ev['worst_regret']:.3f}x (always-direct {ev['always_direct_mean_regret']:.3f}x, "
                f"always-batch {ev['always_batch_mean_regret']:.3f}x)")

    text = f"""# Benchmark summary (generated by `src/python/analyze.py`)

{meta}

## Divergence predictors per distribution
{md_table(preds)}

## Training split: work sweep at {TRAIN_SIZE[0]}x{TRAIN_SIZE[1]} (times in ms)
{md_table(sweep, ".4f")}

## Adaptive policy
Rule: choose sort-then-batch iff `(paths_per_warp - 1) * work > T`. Fitted on the training split only: **T = {cal['threshold']:g}**.
Regret = chosen time / best-of-two time (1.000 = always picked the faster method).

{ev_lines("Training split", ev_train)}
{ev_lines("Held-out test split", ev_test)}

## Test split: other image sizes (times in ms)
{md_table(test, ".4f")}

## Graphs
""" + "\n".join(f"![{g}](graphs/{g})" for g in graphs) + "\n"
    SUMMARY.write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="only fit T on the training split")
    args = ap.parse_args()

    data = load()
    if data.empty:
        raise SystemExit("No benchmark CSV files found in results/raw. Run coa_divergence.exe (or run_all.ps1) first.")
    train, test = data[data["split"] == "train"], data[data["split"] == "test"]
    if train.empty:
        raise SystemExit(f"No training rows ({TRAIN_SIZE[0]}x{TRAIN_SIZE[1]}) found; run the work sweep first.")

    cal = calibrate(train)
    CALIBRATION.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    if args.calibrate:
        print(cal["threshold"])
        return

    t = cal["threshold"]
    ev_train, ev_test = evaluate(train, t), evaluate(test, t)
    graphs = plot_all(data, t)
    write_summary(data, cal, ev_train, ev_test, graphs)

    pd.set_option("display.width", 200)
    print(data[["split", "distribution", "size", "work", "paths_per_warp", "direct_ms", "batch_ms",
                "speedup", "oracle"]].to_string(index=False))
    print(f"\nCalibrated threshold T = {t:g} (training mean regret {cal['train_mean_regret']:.4f})")
    for name, ev in (("train", ev_train), ("test", ev_test)):
        if ev:
            print(f"{name}: accuracy {ev['accuracy']:.1%}, mean regret {ev['mean_regret']:.4f}, "
                  f"worst {ev['worst_regret']:.4f}")
    print(f"Graphs: {', '.join(graphs)} -> {OUT}")
    print(f"Summary: {SUMMARY}")


if __name__ == "__main__":
    main()
