"""Plots daily RGU usage of the idealized timelines (see BuildTimeline.py), alongside
actual usage and the allocation target.

Daily usage is the average number of RGUs running over the day, ie. RGU-hours in the
day divided by the hours of the day covered. RGUs are SLURM's billing (billing_rgus).

Writes two plots: daily usage, and cumulative usage (RGU-days) against the cumulative
allocation target.

Usage:
    python PlotDailyUsage.py            # Writes daily_usage.png and cumulative_usage.png here
"""
import argparse
import datetime
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from BuildTimeline import build_timeline, VARIANTS, DEFAULT_START
from GetJobData import load_jobs, DEFAULT_DB
from UtilsBase import twrite

TARGET_RGUS = 350
INCOMPLETE_DAYS = 7 # Jobs still running or pending aren't in the database yet

VARIANT2LABEL = dict(full="Ideal: cancelled jobs run to time limit",
    until_cancel="Ideal: cancelled jobs run until cancelled",
    none="Ideal: cancelled jobs ignored")
SERIES2SHORT_LABEL = dict(actual="Actual", full="Ideal, time limit", until_cancel="Ideal, until cancelled",
    none="Ideal, cancelled ignored", target="Target")
SERIES2COLOR = dict(full="#2a78d6", until_cancel="#eb6834", none="#1baf7a", actual="#5f5e57")
INK, MUTED, GRID, SURFACE = "#2b2a27", "#6b6a64", "#e4e3de", "#fcfcfb"


def daily_usage(jobs, start, end):
    """Returns (days, usage, covered_hours) where usage[i] is the average RGUs running in
    JobData [jobs] over day days[i], counting only the covered_hours[i] hours of the day
    between [start] and [end].
    """
    first_day = datetime.datetime.combine(start.date(), datetime.time())
    days = [first_day + datetime.timedelta(days=i) for i in range((end - first_day).days + 1)]
    rgu_hours = [0.0] * len(days)
    for j in jobs:
        s, e = max(j.start_time, start), min(j.end_time, end)
        if e <= s:
            continue
        idx = (datetime.datetime.combine(s.date(), datetime.time()) - first_day).days
        while idx < len(days) and days[idx] < e:
            day_end = days[idx] + datetime.timedelta(days=1)
            rgu_hours[idx] += j.billing_rgus * (min(e, day_end) - max(s, days[idx])).total_seconds() / 3600
            idx += 1

    covered_hours = [(min(d + datetime.timedelta(days=1), end) - max(d, start)).total_seconds() / 3600 for d in days]
    return days, [r / h if h > 0 else 0 for r,h in zip(rgu_hours, covered_hours)], covered_hours

def cumulative_rgu_days(usage, covered_hours):
    """Returns the running total of RGU-days at the end of each day."""
    totals, total = [], 0.0
    for u,h in zip(usage, covered_hours):
        total += u * h / 24
        totals.append(total)
    return totals

def label_endpoints_right(ax, series2xy, min_gap_frac=0.035):
    """Marks the last point of each series in [series2xy] and labels it with its (date,
    value) just right of the plot, nudging labels apart so they don't overlap.
    """
    endpoints = sorted([(xy[1][-1], xy[0][-1], series) for series,xy in series2xy.items()])
    y_min, y_max = ax.get_ylim()
    min_gap = min_gap_frac * (y_max - y_min)
    # Push overlapping labels up, then center each group of pushed labels on its points
    # so connectors fan out instead of crossing the labels below them
    label_ys, groups = [], []
    for idx,(y,_,_) in enumerate(endpoints):
        if label_ys and label_ys[-1] + min_gap > y:
            label_ys.append(label_ys[-1] + min_gap)
            groups[-1].append(idx)
        else:
            label_ys.append(y)
            groups.append([idx])
    for group in groups:
        shift = (sum(label_ys[i] for i in group) - sum(endpoints[i][0] for i in group)) / len(group)
        for i in group:
            label_ys[i] -= shift

    for (y, x, series), label_y in zip(endpoints, label_ys):
        color = INK if series == "target" else SERIES2COLOR[series]
        ax.plot([x], [y], marker="o", ms=5, color=color, mec=SURFACE, mew=1.5, zorder=4, clip_on=False)
        ax.annotate(f"{SERIES2SHORT_LABEL[series]}: ({x:%Y-%m-%d}, {y:,.0f})", xy=(x, y), xytext=(1.03, label_y),
            textcoords=("axes fraction", "data"), va="center", ha="left", fontsize=9, color=INK,
            annotation_clip=False, arrowprops=dict(arrowstyle="-", color=color, lw=1, shrinkA=0, shrinkB=3))

def plot(series2xy, target_xy, target_label, ylabel, title, out, incomplete_start, end, steps, target_in_legend=False,
    y_tick_step=None, label_endpoints=False, incomplete_note_top=True):
    """Plots each series in [series2xy] (series -> (x, y)) and the target, and saves to [out]."""
    fig, ax = plt.subplots(figsize=(12, 5.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axvspan(incomplete_start, end, color=GRID, alpha=0.6, lw=0)
    ax.text(incomplete_start + (end - incomplete_start) / 2, 0.98 if incomplete_note_top else 0.02,
        "Incomplete:\nrecent jobs\nnot yet finished", transform=ax.get_xaxis_transform(), ha="center",
        va="top" if incomplete_note_top else "bottom", fontsize=8, color=MUTED)

    for series in ["actual"] + VARIANTS:
        x, y = series2xy[series]
        label = "Actual" if series == "actual" else VARIANT2LABEL[series]
        ax.plot(x, y, color=SERIES2COLOR[series], lw=2 if series != "actual" else 1.5, label=label,
            drawstyle="steps-post" if steps else "default", zorder=3 if series == "actual" else 2)

    ax.plot(*target_xy, color=INK, lw=1.2, ls=(0, (6, 3)), label=target_label if target_in_legend else None)
    if not target_in_legend:
        target_idx = max(i for i,x in enumerate(target_xy[0]) if x <= incomplete_start)
        ax.annotate(target_label, xy=(target_xy[0][target_idx], target_xy[1][target_idx]),
            xytext=(-6, 6), textcoords="offset points", ha="right", va="bottom", fontsize=9, color=INK,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))

    if y_tick_step is not None:
        ax.yaxis.set_major_locator(MultipleLocator(y_tick_step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / 1000:.0f}K"))
    if label_endpoints:
        label_endpoints_right(ax, {**series2xy, "target": target_xy})

    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.set_xlim(series2xy["actual"][0][0], end)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED)
    fig.autofmt_xdate()
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)

    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    twrite(f"Saved plot to {out}")

def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--start", type=str, default=DEFAULT_START,
        help=f"Start of the timeline in ISO format. Default is {DEFAULT_START}")
    P.add_argument("--db", type=str, default=DEFAULT_DB,
        help=f"JSON database written by GetJobData.py. Default is {DEFAULT_DB}")
    P.add_argument("--out_dir", type=str, default=osp.dirname(osp.abspath(__file__)),
        help="Folder to save plots to. Default is this script's folder")
    return P.parse_args()

if __name__ == "__main__":
    args = get_args()
    start = datetime.datetime.fromisoformat(args.start)
    end = datetime.datetime.now().replace(microsecond=0)
    incomplete_start = end - datetime.timedelta(days=INCOMPLETE_DAYS)
    jobs = list(load_jobs(args.db).values())

    series2usage = {v: daily_usage(build_timeline(jobs, start, variant=v).values(), start, end) for v in VARIANTS}
    series2usage["actual"] = daily_usage([j for j in jobs if j.ran], start, end)
    days, _, covered_hours = series2usage["actual"]
    date_range = f"{start.date()} to {end.date()}"

    plot({k: (d, u) for k,(d,u,_) in series2usage.items()},
        target_xy=(days + [end], [TARGET_RGUS] * (len(days) + 1)),
        target_label=f"Allocation target: {TARGET_RGUS} RGUs",
        ylabel="Average RGUs running per day",
        title=f"rrg-keli_gpu daily RGU usage, idealized vs. actual ({date_range})",
        out=osp.join(args.out_dir, "daily_usage.png"),
        incomplete_start=incomplete_start, end=end, steps=True)

    # Cumulative totals are plotted at the end of each day, starting from zero at [start]
    day_ends = [start] + [min(d + datetime.timedelta(days=1), end) for d in days]
    series2cumulative = {k: [0.0] + cumulative_rgu_days(u, h) for k,(_,u,h) in series2usage.items()}
    target_cumulative = [0.0] + cumulative_rgu_days([TARGET_RGUS] * len(days), covered_hours)
    plot({k: (day_ends, c) for k,c in series2cumulative.items()},
        target_xy=(day_ends, target_cumulative),
        target_label=f"Allocation target: {TARGET_RGUS} RGU-days per day",
        ylabel="Cumulative RGU-days",
        title=f"rrg-keli_gpu cumulative RGU usage, idealized vs. actual ({date_range})",
        out=osp.join(args.out_dir, "cumulative_usage.png"),
        incomplete_start=incomplete_start, end=end, steps=False, target_in_legend=True,
        y_tick_step=5000, label_endpoints=True, incomplete_note_top=False)

    complete_idx = max(i for i,d in enumerate(day_ends) if d <= incomplete_start)
    twrite(f"Over complete days ({start.date()} to {day_ends[complete_idx].date()}), target {target_cumulative[complete_idx]:.0f} RGU-days:")
    for series in ["actual"] + VARIANTS:
        _, usage, _ = series2usage[series]
        complete = [u for d,u in zip(days, usage) if d + datetime.timedelta(days=1) <= incomplete_start]
        cumulative = series2cumulative[series][complete_idx]
        twrite(f"  {series:>12}: {cumulative:.0f} RGU-days ({100 * cumulative / target_cumulative[complete_idx]:.0f}% of target), mean {sum(complete) / len(complete):.1f} RGUs/day, days at/above target: {sum(u >= TARGET_RGUS for u in complete)}/{len(complete)}")
