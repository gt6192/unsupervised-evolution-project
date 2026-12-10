"""Create historical Binnians reports from immutable SQLite event records."""

from __future__ import annotations

import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


CAUSES = ("cold", "starvation", "old_age")
COLORS = {"cold": "#557aaf", "starvation": "#d88b27", "old_age": "#247244"}


def historical_reports(database: Path, output_dir: Path, world_name: str = "default", cycle_seconds: float = 5400) -> list[Path]:
    """Write start and midpoint reports, reconstructed up to each world-time cutoff."""
    output_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        run = connection.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not run:
            raise ValueError("No simulation run is available for reporting.")
        run_id = run["id"]
        world = connection.execute("SELECT world_seconds FROM world_state WHERE run_id=?", (run_id,)).fetchone()
        binnians = connection.execute(
            "SELECT born_at, died_at, death_cause FROM binnians WHERE run_id=? ORDER BY born_at", (run_id,)
        ).fetchall()
        if not binnians:
            raise ValueError("No Binnians have been recorded yet.")
        started = min(row["born_at"] for row in binnians)
        latest = float(world["world_seconds"])
        # The start snapshot includes the initial births; midpoint is exactly halfway to now.
        snapshots = [("start", started), ("midpoint", started + (latest - started) / 2)]
        reports: list[Path] = []
        for label, cutoff in snapshots:
            path = output_dir / f"binians-{world_name}-{label}-historical-report.pdf"
            _write_report(path, world_name, binnians, cutoff, cycle_seconds, latest, label)
            reports.append(path)
        return reports
    finally:
        connection.close()


def _write_report(path: Path, world_name: str, rows: list[sqlite3.Row], cutoff: float, cycle_seconds: float, latest: float, label: str) -> None:
    changes: Counter[float] = Counter()
    death_causes: Counter[str] = Counter()
    death_by_day: dict[int, Counter[str]] = {}
    for row in rows:
        if row["born_at"] <= cutoff:
            changes[float(row["born_at"])] += 1
        if row["died_at"] is not None and row["died_at"] <= cutoff:
            died_at = float(row["died_at"])
            changes[died_at] -= 1
            cause = row["death_cause"] or "unknown"
            death_causes[cause] += 1
            death_by_day.setdefault(int(died_at // cycle_seconds) + 1, Counter())[cause] += 1
    times, population, current = [], [], 0
    for second, change in sorted(changes.items()):
        current += change
        times.append((second - min(times[0] if times else second, second)) / cycle_seconds)
        population.append(current)
    visible_rows = [row for row in rows if row["born_at"] <= cutoff]
    alive = sum(row["died_at"] is None or row["died_at"] > cutoff for row in visible_rows)
    with PdfPages(path) as pdf:
        figure = plt.figure(figsize=(11.69, 8.27), facecolor="#f6f8f4")
        figure.suptitle("Binnians historical graph report", fontsize=22, fontweight="bold", x=.06, ha="left", y=.96)
        elapsed = max(0, cutoff - min(row["born_at"] for row in rows)) / cycle_seconds
        figure.text(.06, .905, f"World: {world_name}   •   Snapshot: {label.title()}   •   Elapsed: {elapsed:.2f} world days", fontsize=10)
        figure.text(.06, .88, f"Reconstructed from stored births and deaths. Current run reaches {latest / cycle_seconds:.2f} world days.", fontsize=9, color="#5d6d63")
        grid = figure.add_gridspec(2, 2, left=.06, right=.96, bottom=.1, top=.82, hspace=.38, wspace=.25)
        pop_ax = figure.add_subplot(grid[0, 0])
        pop_ax.plot(times or [0], population or [0], color="#247244", linewidth=2.4, marker="o", markersize=3)
        pop_ax.fill_between(times or [0], population or [0], color="#247244", alpha=.12)
        pop_ax.set_title("Total population", loc="left", fontweight="bold")
        pop_ax.set_xlabel("World days")
        pop_ax.set_ylabel("Binnians")
        pop_ax.grid(axis="y", alpha=.2)
        cause_ax = figure.add_subplot(grid[0, 1])
        causes = [cause for cause in CAUSES if death_causes[cause]] or ["No deaths"]
        values = [death_causes[cause] for cause in causes] if causes[0] != "No deaths" else [0]
        cause_ax.bar(causes, values, color=[COLORS.get(cause, "#b5c0b8") for cause in causes])
        cause_ax.set_title("Deaths by cause", loc="left", fontweight="bold")
        cause_ax.set_ylabel("Deaths")
        cause_ax.grid(axis="y", alpha=.2)
        trend_ax = figure.add_subplot(grid[1, :])
        days = sorted(death_by_day) or [1]
        for cause in CAUSES:
            trend_ax.plot(days, [death_by_day.get(day, Counter())[cause] for day in days], label=cause, color=COLORS[cause], linewidth=2.2, marker="o", markersize=4)
        trend_ax.set_title("Deaths by cause over time", loc="left", fontweight="bold")
        trend_ax.set_xlabel("World day")
        trend_ax.set_ylabel("Deaths")
        trend_ax.set_ylim(bottom=0)
        trend_ax.grid(axis="y", alpha=.2)
        trend_ax.legend(frameon=False, ncol=3, loc="upper left")
        figure.text(.06, .035, f"Population at snapshot: {alive} alive · {len(visible_rows)} born · {sum(death_causes.values())} deaths", fontsize=10, fontweight="bold")
        pdf.savefig(figure)
        plt.close(figure)
