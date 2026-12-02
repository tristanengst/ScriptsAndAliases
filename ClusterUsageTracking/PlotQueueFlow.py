"""Plots, per day, the RGUs of jobs that were eligible to run but waiting in the queue,
alongside the RGUs actually running. Uses historical data only, not idealized timelines.

A job counts as waiting from its eligible time until it started or, if it never started
and was cancelled, until it was cancelled. A record like '123_[5-8%2]' of array elements
cancelled before starting counts as min(number of elements, throttle) jobs, since the
throttle stops the rest from running at once.

Usage:
    python PlotQueueFlow.py                         # Writes queue_flow.png here
"""
import argparse
from collections import namedtuple
import datetime
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from BuildTimeline import parse_array_tasks, DEFAULT_START
from GetJobData import load_jobs, DEFAULT_DB
from PlotDailyUsage import daily_usage, TARGET_RGUS, INCOMPLETE_DAYS, INK, MUTED, GRID, SURFACE
from UtilsBase import twrite

# daily_usage() needs only these attributes
Interval = namedtuple("Interval", ["start_time", "end_time", "billing_rgus"])

RUNNING_COLOR, WAITING_COLOR = "#2a78d6", "#eb6834"


def waiting_intervals(jobs):
    """Returns an Interval for the time each JobData in [jobs] spent eligible but waiting."""
    intervals = []
    for j in jobs:
        end = j.start_time if j.ran else (j.end_time if j.state == "CANCELLED" else None)
        if j.eligible_time is None or end is None or end <= j.eligible_time:
            continue
        num_jobs = 1
        if j.array_job_id is not None and j.array_task_id is None:
            num_jobs = len(parse_array_tasks(j.job_id))
            num_jobs = min(num_jobs, j.array_throttle) if j.array_throttle else num_jobs
        intervals.append(Interval(j.eligible_time, end, j.billing_rgus * num_jobs))
    return intervals

def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--start", type=str, default=DEFAULT_START,
        help=f"Start of the plot in ISO format. Default is {DEFAULT_START}")
    P.add_argument("--db", type=str, default=DEFAULT_DB,
        help=f"JSON database written by GetJobData.py. Default is {DEFAULT_DB}")
    P.add_argument("--out_dir", type=str, default=osp.dirname(osp.abspath(__file__)),
        help="Folder to save the plot to. Default is this script's folder")
    return P.parse_args()

if __name__ == "__main__":
    args = get_args()
    start = datetime.datetime.fromisoformat(args.start)
    end = datetime.datetime.now().replace(microsecond=0)
    incomplete_start = end - datetime.timedelta(days=INCOMPLETE_DAYS)
    jobs = list(load_jobs(args.db).values())

    days, running, _ = daily_usage([j for j in jobs if j.ran], start, end)
    _, waiting, _ = daily_usage(waiting_intervals(jobs), start, end)

    fig, ax = plt.subplots(figsize=(12, 5.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axvspan(incomplete_start, end, color=GRID, alpha=0.6, lw=0)
    ax.text(incomplete_start + (end - incomplete_start) / 2, 0.98, "Incomplete:\nrecent jobs\nnot yet finished",
        transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=MUTED)

    ax.plot(days, running, color=RUNNING_COLOR, lw=2, drawstyle="steps-post", label="Running (actual usage)")
    ax.plot(days, waiting, color=WAITING_COLOR, lw=2, drawstyle="steps-post", label="Eligible but waiting in queue")
    ax.axhline(TARGET_RGUS, color=INK, lw=1.2, ls=(0, (6, 3)), label=f"Allocation target: {TARGET_RGUS} RGUs")

    ax.set_ylabel("Average RGUs per day", color=INK)
    ax.set_title(f"rrg-keli_gpu RGUs running vs. waiting in the queue ({start.date()} to {end.date()})",
        color=INK, loc="left", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.set_xlim(days[0], end)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED)
    fig.autofmt_xdate()
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)

    out = osp.join(args.out_dir, "queue_flow.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    twrite(f"Saved plot to {out}")

    complete = [(d, r, w) for d,r,w in zip(days, running, waiting) if d + datetime.timedelta(days=1) <= incomplete_start]
    twrite(f"Over {len(complete)} complete days: mean running {sum(r for _,r,_ in complete) / len(complete):.0f} RGUs, mean waiting {sum(w for _,_,w in complete) / len(complete):.0f} RGUs")
    twrite(f"Days with waiting >= 350 - running (enough queued to reach the target): {sum(w >= TARGET_RGUS - r > 0 for _,r,w in complete)}/{len(complete)}")
    twrite("Days with the most RGUs waiting:")
    for d,r,w in sorted(complete, key=lambda x: -x[2])[:8]:
        twrite(f"  {d.date()}: waiting {w:,.0f}, running {r:,.0f}")
