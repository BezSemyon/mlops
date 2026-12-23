"""Training curves (PNG) built from Lightning's CSV log."""

import csv
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

# Fixed categorical order: series 1 = train (blue), series 2 = validation (orange)
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
FIGURE_SIZE_INCHES = (7.0, 4.2)
FIGURE_DPI = 130
LINE_WIDTH = 2.0
MARKER_SIZE = 6
INDEX_COLUMNS = ("epoch", "step")


def read_epoch_metrics(metrics_csv: Path) -> dict[str, dict[int, float]]:
    """metric name -> {epoch: value}, taken from Lightning's metrics.csv."""
    history: dict[str, dict[int, float]] = defaultdict(dict)
    with metrics_csv.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if not row.get("epoch"):
                continue
            epoch = int(row["epoch"])
            for name, value in row.items():
                if name not in INDEX_COLUMNS and value:
                    history[name][epoch] = float(value)
    return history


def draw_metric_plot(
    history: dict[str, dict[int, float]], title: str, metric_names: Sequence[str]
) -> Figure | None:
    figure = Figure(figsize=FIGURE_SIZE_INCHES, dpi=FIGURE_DPI)
    axes = figure.subplots()
    drawn = 0
    for color, metric_name in zip(SERIES_COLORS, metric_names, strict=False):
        values = history.get(metric_name)
        if not values:
            logger.warning("Metric %s not found in the training log", metric_name)
            continue
        epochs = sorted(values)
        points = [values[epoch] for epoch in epochs]
        human_epochs = [epoch + 1 for epoch in epochs]
        axes.plot(
            human_epochs,
            points,
            color=color,
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
            label=metric_name,
        )
        axes.annotate(
            f"{points[-1]:.3f}",
            xy=(human_epochs[-1], points[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_PRIMARY,
            fontsize=9,
        )
        drawn += 1
    if drawn == 0:
        return None
    axes.set_title(title, color=TEXT_PRIMARY, loc="left")
    axes.set_xlabel("epoch", color=TEXT_SECONDARY)
    axes.grid(True, color=GRID_COLOR, linewidth=0.8)
    axes.tick_params(colors=TEXT_SECONDARY)
    axes.xaxis.get_major_locator().set_params(integer=True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID_COLOR)
    if drawn > 1:
        axes.legend(frameon=False, labelcolor=TEXT_PRIMARY)
    figure.tight_layout()
    return figure


def save_training_plots(metrics_csv: Path, plots_dir: Path, plots: Mapping) -> list[Path]:
    """`plots` maps a file name to {title, metrics} (see configs/logging)."""
    history = read_epoch_metrics(metrics_csv)
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for plot_name, plot_cfg in plots.items():
        figure = draw_metric_plot(history, plot_cfg["title"], plot_cfg["metrics"])
        if figure is None:
            continue
        plot_path = plots_dir / f"{plot_name}.png"
        figure.savefig(plot_path)
        saved_paths.append(plot_path)
        logger.info("Saved plot %s", plot_path)
    return saved_paths
