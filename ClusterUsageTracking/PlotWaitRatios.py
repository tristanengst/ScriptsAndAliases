"""Plots, for each block of days and each GPU request and time limit, the mean over jobs
of wait / time limit, ie. how long jobs waited relative to how long they asked to run.
Uses the same jobs, groups, colors and markers as PlotWeeklyWaits.py, including treating
long-queued cancelled jobs of TREAT_CANCELLED_AS_RUN_USERS as having run.

Usage:
    python PlotWaitRatios.py                        # 4×H100 and 8×H100 in 3-day blocks; writes 3day_wait_ratios_4x_8xH100.png
    python PlotWaitRatios.py --block_days 7 --only_gpus 1 2 4 8
"""
import argparse
from collections import defaultdict
import datetime
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from BuildTimeline import DEFAULT_START
from GetJobData import load_jobs, DEFAULT_DB
from PlotDailyUsage import INK, MUTED, GRID, SURFACE
from PlotWeeklyWaits import (as_run_if_long_cancelled, bucket_color, gpu_bucket, time_bucket,
    CONFIG_PALETTE, FULL_GPU_COUNTS, GPU_BUCKET2COLOR, GPU_BUCKET2TIME_COLORS, TIME_BUCKET2LIGHTNESS,
    TIME_BUCKET2MARKER, TREAT_CANCELLED_AS_RUN_HOURS, TREAT_CANCELLED_AS_RUN_USERS)
from UtilsBase import twrite

REFERENCE_RATIOS = {0.5: "wait = ½ time limit", 1: "wait = time limit"}


def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--start", type=str, default=DEFAULT_START,
        help=f"Start of the plot in ISO format. Default is {DEFAULT_START}")
    P.add_argument("--db", type=str, default=DEFAULT_DB,
        help=f"JSON database written by GetJobData.py. Default is {DEFAULT_DB}")
    P.add_argument("--block_days", type=int, default=3,
        help="Number of days in each block. Default is 3")
    P.add_argument("--only_gpus", type=int, nargs="+", default=[4, 8], choices=FULL_GPU_COUNTS,
        help="Only plot jobs requesting these numbers of full H100s. Default is 4 and 8")
    P.add_argument("--out_dir", type=str, default=osp.dirname(osp.abspath(__file__)),
        help="Folder to save the plot to. Default is this script's folder")
    return P.parse_args()

if __name__ == "__main__":
    args = get_args()
    start = datetime.datetime.fromisoformat(args.start)
    end = datetime.datetime.now().replace(microsecond=0)
    included_buckets = {f"{n}×H100" for n in args.only_gpus}
    jobs = [j for j in load_jobs(args.db).values() if j.eligible_time is not None and j.eligible_time >= start
        and gpu_bucket(j) in included_buckets]
    jobs = [j for j in map(as_run_if_long_cancelled, jobs) if j is not None and j.time_limit_hours]

    first_day = min(j.eligible_time for j in jobs).date()
    def block_of(t):
        return first_day + datetime.timedelta(days=(t.date() - first_day).days // args.block_days * args.block_days)
    last = max(block_of(j.eligible_time) for j in jobs)
    blocks = [first_day + datetime.timedelta(days=i) for i in range(0, (last - first_day).days + 1, args.block_days)]

    # Same colors as PlotWeeklyWaits.py: one per GPU request and time limit when they fit
    gpu_order, time_order = list(GPU_BUCKET2COLOR), list(TIME_BUCKET2LIGHTNESS)
    legend_buckets = [g for g in gpu_order if g in included_buckets]
    all_configs = [(g, t) for g in legend_buckets for t in time_order]
    def config_color(gpu, time):
        if len(all_configs) > len(CONFIG_PALETTE):
            return bucket_color(gpu, time)
        elif all(g in GPU_BUCKET2TIME_COLORS for g in legend_buckets):
            return GPU_BUCKET2TIME_COLORS[gpu][time_order.index(time)]
        return CONFIG_PALETTE[all_configs.index((gpu, time))]

    block_config2ratios = defaultdict(list)
    for j in jobs:
        block_config2ratios[(block_of(j.eligible_time), (gpu_bucket(j), time_bucket(j)))].append(
            j.queue_hours_started / j.time_limit_hours)

    fig, ax = plt.subplots(figsize=(20, 8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xs = [b + datetime.timedelta(days=args.block_days / 2) for b in blocks]
    for i in range(0, len(blocks), 2):
        ax.axvspan(blocks[i], blocks[i] + datetime.timedelta(days=args.block_days), color=GRID, alpha=0.35, lw=0, zorder=0)
    for ratio, label in REFERENCE_RATIOS.items():
        ax.axhline(ratio, color=INK, lw=1, ls=(0, (6, 3)), zorder=1)
        ax.text(blocks[-1] + datetime.timedelta(days=args.block_days), ratio, f"{label} ", va="bottom" if ratio == max(REFERENCE_RATIOS) else "top", ha="right",
            fontsize=8, color=INK, zorder=4, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))

    config2overall = dict()
    for gpu, time in all_configs:
        means = [block_config2ratios.get((b, (gpu, time))) for b in blocks]
        ys = [sum(r) / len(r) if r else float("nan") for r in means]
        ratios = [r for b in blocks for r in block_config2ratios.get((b, (gpu, time)), [])]
        if not ratios:
            continue
        config2overall[(gpu, time)] = (sum(ratios) / len(ratios), len(ratios))
        ax.plot(xs, ys, color=config_color(gpu, time), lw=2, marker=TIME_BUCKET2MARKER[time], ms=6, zorder=3,
            label=f"{gpu}, {time}", path_effects=[path_effects.withStroke(linewidth=4, foreground=SURFACE)])

    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.set_xlim(blocks[0], blocks[-1] + datetime.timedelta(days=args.block_days))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b:%Y-%m-%d}" for b in blocks], rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel(f"{args.block_days}-day block the job became eligible, labeled by its first day", color=INK)
    ax.set_ylabel("Mean of wait ÷ time limit", color=INK)
    jobs_desc = ", ".join(f"{n}×H100" for n in sorted(args.only_gpus))
    ax.set_title(f"rrg-keli_gpu jobs ({jobs_desc} only): mean wait relative to time requested, per {args.block_days}-day block "
        f"({start.date()} to {end.date()})\nEach point is the mean over a block's jobs of (eligible-to-start wait) ÷ (time limit); "
        "color is GPU request and time limit; marker shape is time limit",
        color=INK, loc="left", fontsize=11)
    ax.text(0.99, 0.98, f"{', '.join(sorted(TREAT_CANCELLED_AS_RUN_USERS))} jobs cancelled after >{TREAT_CANCELLED_AS_RUN_HOURS}h queued "
        "count as starting when cancelled", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    ax.legend(ncol=len(legend_buckets), loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False,
        fontsize=8, labelcolor=INK)

    suffix = "_".join(f"{n}x" for n in sorted(args.only_gpus)) + "H100"
    out = osp.join(args.out_dir, f"{args.block_days}day_wait_ratios_{suffix}.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    twrite(f"Saved plot of {len(jobs)} jobs in {len(blocks)} {args.block_days}-day blocks to {out}")
    twrite("Mean of wait ÷ time limit over all jobs in each group:")
    for (gpu, time), (mean, n) in config2overall.items():
        twrite(f"  {gpu}, {time:>5}: {mean:6.2f}× over {n} jobs")
