"""The figures, all written to figures/ as PNG.

Error axes are labelled in cycles, the unit RUL and RMSE share, so the
numbers can be read as "wrong by about this many cycles".
"""

from pathlib import Path

import matplotlib

# Agg renders straight to file and needs no display, so run.py works headless.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from . import sensors

TRAIN_COLOR = "#2a78d6"
VALIDATION_COLOR = "#eb6834"
REFERENCE_COLOR = "#52514e"


def _style(ax):
    """Push the frame and grid behind the data.

    The marks should carry the figure; the scaffolding only needs to be
    legible enough to read a value off.
    """
    ax.grid(True, color="#d8d7d2", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4af")
    ax.tick_params(colors="#52514e", labelsize=9)
    return ax


def plot_predicted_vs_actual(y_true, y_pred, title, ax):
    """Scatter predicted against actual RUL with the perfect-prediction line.

    Points are translucent because the per-cycle data stacks thousands deep;
    the density is the signal. Deviation from the dashed line is the error,
    and its *shape* is the diagnosis -- a curve means bias, scatter means
    variance.
    """
    _style(ax)
    ax.scatter(y_true, y_pred, s=8, alpha=0.2, color=TRAIN_COLOR, linewidths=0)

    # y = x is where a perfect model would put every point.
    limit = max(max(y_true), max(y_pred))
    ax.plot([0, limit], [0, limit], "--", linewidth=2, color=REFERENCE_COLOR, label="Perfect prediction")

    # Predictions below zero are physically impossible -- an engine cannot
    # have negative life left -- so mark the boundary when any cross it.
    if min(y_pred) < 0:
        ax.axhline(0, linewidth=1.5, color="#e34948", label="Impossible (negative RUL)")

    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    return ax


def plot_clip_comparison(uncapped, capped, figures_dir="figures"):
    """Linear regression predicted-vs-actual, uncapped beside capped at 150.

    Each argument is the (y_true, y_pred) pair from the same held-out fold.
    Side by side they show what the clip did: the uncapped panel fans out
    above ~150 where the sensors no longer separate the engines, and that
    region is what the train/validation gap was made of.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))

    plot_predicted_vs_actual(*uncapped, "Uncapped target", left)
    plot_predicted_vs_actual(*capped, "Target capped at 150 cycles", right)

    fig.suptitle("Linear regression on held-out engines", fontsize=12.5)
    fig.tight_layout()
    return save_figure(fig, "linear_regression_clip", figures_dir)


def _plot_sweep(ax, sweep, parameter, xlabel, title, chosen):
    """Draw one training/validation RMSE curve pair with std bands.

    `chosen` is the setting this project settled on; it gets a marker so the
    figure says what was picked, not just what was tried.
    """
    _style(ax)
    for column, color, label in [
        ("train_rmse", TRAIN_COLOR, "Training"),
        ("val_rmse", VALIDATION_COLOR, "Validation"),
    ]:
        mean, std = sweep[f"{column}_mean"], sweep[f"{column}_std"]
        ax.plot(sweep["x"], mean, "o-", linewidth=2, markersize=8, color=color, label=label)
        # The band is +/- 1 std across the five folds. It is wide relative to
        # the movement in the validation curve, which is why the text reports
        # the paired per-fold comparison rather than resting on these means.
        ax.fill_between(sweep["x"], mean - std, mean + std, color=color, alpha=0.15, linewidth=0)

    chosen_x = sweep.loc[sweep[parameter] == str(chosen), "x"].iloc[0]
    ax.axvline(chosen_x, color=REFERENCE_COLOR, linewidth=1, linestyle=":", zorder=0)
    ax.annotate(
        f"chosen: {chosen}",
        xy=(chosen_x, ax.get_ylim()[0]),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=8.5,
        color=REFERENCE_COLOR,
    )

    ax.set_xticks(sweep["x"])
    ax.set_xticklabels(sweep[parameter])
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    return ax


def _label_validation_ends(ax, sweep):
    """Print the validation RMSE at the best and the largest setting.

    The shared y-axis is set by the forest's training curve, which drops to
    about 9 cycles, so boosting's rise past its minimum is real but too small
    to see. The numbers carry it where the pixels cannot.
    """
    best = sweep["val_rmse_mean"].idxmin()
    last = sweep.index[-1]
    # dict.fromkeys drops the duplicate if the minimum is the last setting,
    # which would otherwise print the two labels on top of each other.
    for row in dict.fromkeys([best, last]):
        ax.annotate(
            f"{sweep.loc[row, 'val_rmse_mean']:.2f}",
            xy=(sweep.loc[row, "x"], sweep.loc[row, "val_rmse_mean"]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=VALIDATION_COLOR,
        )


def plot_complexity_sweeps(rf_sweep, gb_sweep, figures_dir="figures"):
    """The two complexity sweeps on a shared y-axis.

    Sharing the axis is the point of putting them together: it makes the two
    shapes directly comparable. The forest's validation curve flattens and
    stays flat, because bagging averages the individual trees' errors away.
    Boosting's turns back up, because each tree fits the last ensemble's
    residuals and eventually that means fitting noise.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)

    _plot_sweep(left, rf_sweep, "max_depth", "max_depth", "Random Forest", chosen=10)
    _plot_sweep(
        right, gb_sweep, "n_estimators", "n_estimators (log scale)", "Gradient Boosting", chosen=200
    )
    _label_validation_ends(right, gb_sweep)

    # Log scale because the grid spans 50 to 1000; on a linear axis the four
    # smaller values would bunch against the left edge.
    right.set_xscale("log")
    right.set_xticks(gb_sweep["x"])
    right.set_xticklabels(gb_sweep["n_estimators"])
    right.minorticks_off()

    left.set_ylabel("RMSE (cycles)")
    fig.suptitle("Complexity sweeps, 5-fold engine-grouped CV", fontsize=12.5)
    fig.tight_layout()
    return save_figure(fig, "complexity_sweeps", figures_dir)


def plot_model_comparison(cv_summary, figures_dir="figures"):
    """Bar chart of cross-validated validation RMSE, one bar per model.

    Error bars are the standard deviation across the five folds. They overlap
    for the two tree models, which is the finding: those two are not
    separable on 100 engines.
    """
    validation = cv_summary[cv_summary["split"] == "validation"]

    fig, ax = plt.subplots(figsize=(7, 4.6))
    _style(ax)

    bars = ax.bar(
        validation["model"],
        validation["rmse_mean"],
        yerr=validation["rmse_std"],
        width=0.6,
        color=TRAIN_COLOR,
        capsize=5,
        error_kw={"ecolor": REFERENCE_COLOR, "elinewidth": 1.5},
    )

    # Label each bar directly: three values is few enough that the reader
    # should not have to measure them against the axis. Sit the label clear of
    # the error bar's top cap rather than the bar's own height.
    for bar, value, spread in zip(bars, validation["rmse_mean"], validation["rmse_std"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + spread + 1.0,
            f"{value:.2f}",
            ha="center",
            fontsize=10,
            color="#0b0b0b",
        )

    ax.set_ylabel("Validation RMSE (cycles)")
    ax.set_ylim(0, validation["rmse_mean"].max() * 1.3)
    ax.set_title("Model comparison, 5-fold engine-grouped CV\n(lower is better)", fontsize=11.5)
    fig.tight_layout()
    return save_figure(fig, "model_comparison", figures_dir)


def plot_feature_importance(table, figures_dir="figures", top=10):
    """The top sensors by built-in importance, beside the shuffle check.

    Both panels keep the same sensor order, so a bar that is longer on the
    right than its position suggests is a place where the two disagree.
    """
    rows = table.head(top).iloc[::-1]
    labels = [sensors.label(code) for code in rows["code"]]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax in (left, right):
        _style(ax)
        ax.grid(False, axis="y")

    left.barh(labels, rows["importance"], height=0.62, color=TRAIN_COLOR)
    right.barh(
        labels,
        rows["rmse_increase"],
        xerr=rows["rmse_increase_std"],
        height=0.62,
        color=TRAIN_COLOR,
        capsize=3,
        error_kw={"ecolor": REFERENCE_COLOR, "elinewidth": 1.2},
    )

    for y, value in enumerate(rows["importance"]):
        left.text(value + 0.01, y, f"{value:.3f}", va="center", fontsize=9, color="#0b0b0b")
    for y, (value, spread) in enumerate(zip(rows["rmse_increase"], rows["rmse_increase_std"])):
        right.text(value + spread + 0.15, y, f"{value:.1f}", va="center", fontsize=9, color="#0b0b0b")

    left.set_xlim(0, rows["importance"].max() * 1.15)
    right.set_xlim(0, (rows["rmse_increase"] + rows["rmse_increase_std"]).max() * 1.12)
    left.set_title("Built-in importance", fontsize=11)
    left.set_xlabel("Share of error reduction in the trees")
    right.set_title("Shuffle test on held-out engines", fontsize=11)
    right.set_xlabel("Increase in RMSE when shuffled (cycles)")
    fig.suptitle("What the random forest relies on", fontsize=12.5)
    fig.tight_layout()
    return save_figure(fig, "feature_importance", figures_dir)


def plot_sensor_trends(train, figures_dir="figures", codes=("S11", "S9", "S4", "S12"), window=200):
    """The top sensors over the last cycles before failure, all engines.

    The line is the median engine and the band covers the middle 80%.
    Expects an uncapped target, because the x-axis is true cycles to failure.
    """
    recent = train[train["RUL"] <= window]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, code in zip(axes.flat, codes):
        _style(ax)
        spread = recent.groupby("RUL")[code].quantile([0.1, 0.5, 0.9]).unstack()
        ax.fill_between(
            spread.index, spread[0.1], spread[0.9], color=TRAIN_COLOR, alpha=0.18, linewidth=0,
            label="Middle 80% of engines",
        )
        ax.plot(spread.index, spread[0.5], color=TRAIN_COLOR, linewidth=2, label="Median engine")
        ax.set_title(f"{sensors.label(code)}", fontsize=11)
        ax.set_ylabel(sensors.symbol(code))
        ax.ticklabel_format(axis="y", useOffset=False)

    # Failure belongs on the right, so time reads left to right.
    axes[0, 0].set_xlim(window, 0)
    for ax in axes[1]:
        ax.set_xlabel("Cycles until failure")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Top four sensors as engines approach failure (100 training engines)", fontsize=12.5)
    fig.tight_layout()
    return save_figure(fig, "sensor_trends", figures_dir)


def _draw_tree(ax, tree, features, leaf_word, title, levels=2):
    """Draw the first splits of one fitted tree with sensor names."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.2, levels + 0.35)
    ax.set_title(title, fontsize=11, loc="left")
    fitted = tree.tree_

    def draw(node, depth, left, right):
        x, y = (left + right) / 2, levels - depth
        is_split = depth < levels and fitted.children_left[node] != -1
        lines = []
        if is_split:
            code = features[fitted.feature[node]]
            lines.append(f"{sensors.label(code)}\n≤ {fitted.threshold[node]:,.2f} ?")
            for child, low, high, word in [
                (fitted.children_left[node], left, x, "yes"),
                (fitted.children_right[node], x, right, "no"),
            ]:
                child_x = (low + high) / 2
                ax.plot([x, child_x], [y, y - 1], color="#b5b4af", linewidth=1.5, zorder=1)
                ax.text(
                    (x + child_x) / 2, y - 0.5, word, fontsize=9, ha="center", va="center",
                    color=REFERENCE_COLOR, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                )
                draw(child, depth + 1, low, high)
        lines.append(leaf_word.format(fitted.value[node].item()))
        ax.text(
            x, y, "\n".join(lines), fontsize=9, ha="center", va="center", color="#0b0b0b", zorder=2,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#e6effa" if is_split else "#f3f2ee",
                "edgecolor": TRAIN_COLOR if is_split else "#b5b4af",
            },
        )

    draw(0, 0, 0.0, 1.0)


def plot_tree_models(forest, boosting, features, figures_dir="figures"):
    """The first two splits of one real tree from each ensemble.

    A forest tree predicts remaining life directly. A boosting tree predicts
    a correction to the running total, which is why its values can be
    negative.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8.4))
    _draw_tree(
        top, forest.estimators_[0], features, "average RUL: {:.0f} cycles",
        f"Random forest: tree 1 of {len(forest.estimators_)} (first 2 of {forest.max_depth} levels). "
        "Final answer = average of all trees.",
    )
    _draw_tree(
        bottom, boosting.estimators_[0, 0], features, "correction: {:+.0f} cycles",
        f"Gradient boosting: tree 1 of {len(boosting.estimators_)} (first 2 of {boosting.max_depth} levels). "
        f"Final answer = starting average + {boosting.learning_rate} × each tree's correction.",
    )
    fig.tight_layout(h_pad=2)
    return save_figure(fig, "tree_models", figures_dir)


def plot_engine_diagram(table, figures_dir="figures"):
    """Simplified engine layout showing where the top five sensors sit.

    A schematic, not to scale. The HPC is highlighted because it is the part
    that degrades in FD001.
    """
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_axis_off()
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)

    # name, left edge, right edge, half-height at each edge
    parts = [
        ("Fan", 1.0, 1.7, 1.75, 1.75),
        ("LPC", 2.2, 3.4, 0.95, 0.8),
        ("HPC", 3.6, 5.6, 0.8, 0.45),
        ("Combustor", 5.8, 7.0, 0.5, 0.5),
        ("HPT", 7.2, 7.9, 0.5, 0.65),
        ("LPT", 8.1, 9.5, 0.7, 1.0),
    ]
    middle = 2.9
    ax.plot([1.0, 9.9], [middle, middle], color="#b5b4af", linewidth=4, zorder=0)
    for part, left, right, start, end in parts:
        failing = part == "HPC"
        ax.fill(
            [left, right, right, left],
            [middle + start, middle + end, middle - end, middle - start],
            facecolor=VALIDATION_COLOR if failing else "#e8e7e2",
            edgecolor="white" if failing else "#b5b4af",
            linewidth=1.2,
        )
        ax.text((left + right) / 2, middle, part, ha="center", va="center", fontsize=10,
                color="#0b0b0b", fontweight="bold" if failing else "normal")

    ax.annotate("", xy=(0.9, middle), xytext=(0.1, middle), arrowprops={"arrowstyle": "->", "color": REFERENCE_COLOR})
    ax.text(0.5, middle + 0.15, "air in", ha="center", fontsize=9, color=REFERENCE_COLOR)
    ax.annotate("", xy=(10.9, middle), xytext=(10.0, middle), arrowprops={"arrowstyle": "->", "color": REFERENCE_COLOR})
    ax.text(10.45, middle + 0.15, "exhaust", ha="center", fontsize=9, color=REFERENCE_COLOR)

    # code: (point measured, label position)
    places = {
        "S11": ((5.6, middle + 0.4), (4.9, 5.2)),
        "S7": ((5.6, middle - 0.4), (4.1, 0.75)),
        "S12": ((6.4, middle + 0.5), (8.0, 5.2)),
        "S4": ((9.5, middle + 0.9), (10.7, 4.6)),
        "S9": ((7.05, middle), (7.6, 0.75)),
    }
    for rank, row in table.head(5).iterrows():
        if row["code"] not in places:
            continue
        point, text_at = places[row["code"]]
        ax.annotate(
            f"#{rank + 1}  {row['symbol']} ({row['code']})\n{row['name']}",
            xy=point, xytext=text_at, ha="center", va="center", fontsize=9.5, color="#0b0b0b",
            arrowprops={"arrowstyle": "-", "color": REFERENCE_COLOR, "linewidth": 1},
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": REFERENCE_COLOR},
            zorder=3,
        )
        ax.plot(*point, "o", color=REFERENCE_COLOR, markersize=7, markeredgecolor="white", zorder=4)

    ax.set_title(
        "Where the five most important sensors sit (simplified, not to scale)\n"
        "Orange = high-pressure compressor, the part that degrades in FD001",
        fontsize=11.5,
    )
    return save_figure(fig, "engine_diagram", figures_dir)


def save_figure(fig, name, figures_dir="figures"):
    """Write a figure to figures_dir/<name>.png and close it."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
