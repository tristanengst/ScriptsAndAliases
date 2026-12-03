"""Plots each job that ran as a vertical bar at x = its eligible time. Bars are drawn
with opacity proportional to the job's RGUs, so overlapping bars build up a RGU-weighted
density. Uses historical data. Writes two plots:

job_spans.png           -- bars span y = the job's start to end time. The gap between
                            the y = x diagonal and the bottom of a bar is the job's wait.
job_spans_relative.png  -- the same, but y is hours since the job became eligible, so
                            bars span its wait to its wait plus its runtime.

Usage:
    python PlotJobSpans.py                          # Writes both plots here
"""
import argparse
import datetime
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import MultipleLocator

from BuildTimeline import DEFAULT_START
from GetJobData import load_jobs, DEFAULT_DB
from PlotDailyUsage import INK, MUTED, GRID, SURFACE
from UtilsBase import twrite

BAR_COLOR = "#2a78d6"
ALPHA_PER_RGU = 0.15 / 12.2 # A single H100 (12.2 RGUs) is drawn at opacity 0.15
RELATIVE_MAX_HOURS = 168    # Y-axis limit of the relative plot; 99.6% of jobs fit


def bar_colors(jobs):
    return [to_rgba(BAR_COLOR, min(1.0, j.billing_rgus * ALPHA_PER_RGU)) for j in jobs]

def style_axes(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

def save(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    twrite(f"Saved plot to {out}")

def plot_absolute(jobs, start, end, out):
    fig, ax = plt.subplots(figsize=(10, 10), facecolor=SURFACE)
    ax.vlines([j.eligible_time for j in jobs], [j.start_time for j in jobs], [j.end_time for j in jobs],
        colors=bar_colors(jobs), lw=2)
    ax.plot([start, end], [start, end], color=INK, lw=1, ls=(0, (6, 3)), label="Started as soon as eligible (y = x)")
    ax.set_xlim(start, end)
    ax.set_ylim(start, end)
    ax.set_aspect("equal")
    style_axes(ax, f"rrg-keli_gpu jobs: eligible time vs. when they ran ({start.date()} to {end.date()})\n"
        "Opacity proportional to RGUs; gap above the diagonal is time spent queued",
        "Eligible time", "Running time (bar spans start to end)")
    ax.yaxis.set_major_locator(mdates.MonthLocator())
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    save(fig, out)

def plot_relative(jobs, start, end, out):
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=SURFACE)
    waits = [j.queue_hours_started for j in jobs]
    ax.vlines([j.eligible_time for j in jobs], waits, [w + j.run_hours for w,j in zip(waits, jobs)],
        colors=bar_colors(jobs), lw=2)
    ax.axhline(0, color=INK, lw=1, ls=(0, (6, 3)))
    ax.set_xlim(start, end)
    ax.set_ylim(0, RELATIVE_MAX_HOURS)
    ax.yaxis.set_major_locator(MultipleLocator(24))

    num_clipped = sum(w + j.run_hours > RELATIVE_MAX_HOURS for w,j in zip(waits, jobs))
    style_axes(ax, f"rrg-keli_gpu jobs: when they ran relative to becoming eligible ({start.date()} to {end.date()})\n"
        "Bars span wait to wait + runtime; opacity proportional to RGUs; height above 0 is time spent queued",
        "Eligible time", "Hours since eligible")
    ax.text(0.99, 0.98, f"{num_clipped} of {len(jobs)} jobs extend past {RELATIVE_MAX_HOURS}h and are cut off",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    save(fig, out)

def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--start", type=str, default=DEFAULT_START,
        help=f"Start of the plot in ISO format. Default is {DEFAULT_START}")
    P.add_argument("--db", type=str, default=DEFAULT_DB,
        help=f"JSON database written by GetJobData.py. Default is {DEFAULT_DB}")
    P.add_argument("--out_dir", type=str, default=osp.dirname(osp.abspath(__file__)),
        help="Folder to save the plots to. Default is this script's folder")
    return P.parse_args()

if __name__ == "__main__":
    args = get_args()
    start = datetime.datetime.fromisoformat(args.start)
    end = datetime.datetime.now().replace(microsecond=0)
    jobs = [j for j in load_jobs(args.db).values()
        if j.ran and j.eligible_time is not None and j.end_time > start]
    twrite(f"Plotting {len(jobs)} jobs")

    plot_absolute(jobs, start, end, osp.join(args.out_dir, "job_spans.png"))
    plot_relative(jobs, start, end, osp.join(args.out_dir, "job_spans_relative.png"))
