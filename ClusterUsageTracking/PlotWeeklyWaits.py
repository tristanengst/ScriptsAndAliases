"""Plots every job that ran as a bar from its wait to its wait plus its runtime (hours
since it became eligible), grouped by the week or day it became eligible.
    --interval week -- within each week's block, jobs are placed side by side, sorted by
                        GPU request, then time limit, then eligible time
    --interval day  -- each block of --block_days days has one slice per GPU request and
                        time limit present in it, in which all the block's such jobs are
                        drawn semi-transparently, so overlapping jobs build up opacity.
                        For each GPU request, a line connects the mean wait of each
                        block's jobs
Hue shows the GPU
request; darkness shows the time limit (darker is longer). When at most two GPU requests
are plotted, each GPU request and time limit instead gets its own hue from
CONFIG_PALETTE, and in daily plots its own mean-wait line, with marker shape showing the
time limit. Only H100 jobs (full GPUs or
MIG slices) are plotted; the few jobs requesting other GPU types are left out. Uses
historical data, except that jobs of users in TREAT_CANCELLED_AS_RUN_USERS that waited
over TREAT_CANCELLED_AS_RUN_HOURS before being cancelled without running are treated as
having started when they were cancelled and run for their full time limit.

Usage:
    python PlotWeeklyWaits.py                       # Writes weekly_waits.png here
    python PlotWeeklyWaits.py --only_gpus 4 8       # Only 4×H100 and 8×H100 jobs; writes weekly_waits_4x_8xH100.png
    python PlotWeeklyWaits.py --interval day        # Writes daily_waits.png
    python PlotWeeklyWaits.py --interval day --block_days 3 --only_gpus 4 8  # Writes 3day_waits_4x_8xH100.png
"""
import argparse
import colorsys
import dataclasses
from collections import defaultdict
import datetime
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import matplotlib.patheffects as path_effects
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from BuildTimeline import DEFAULT_START
from GetJobData import load_jobs, DEFAULT_DB
from PlotDailyUsage import INK, MUTED, GRID, SURFACE
from UtilsBase import twrite

TREAT_CANCELLED_AS_RUN_USERS = {"tme3"}
TREAT_CANCELLED_AS_RUN_HOURS = 24
MIN_BREAK_FRAC = 0.25  # Break the y-axis only across an empty stretch at least this fraction of its range
WEEK_GAP = 0.2      # Gap between weeks' blocks, as a fraction of a block's width
DAY_GAP = 0.3       # Gap between days' blocks, as a fraction of a block's width
DAY_ALPHA = 0.4     # Opacity of each job in daily plots
DAY_FIG_WIDTH = 20  # Width of daily plots in inches

# GPU buckets in plotting order, with their colors
GPU_BUCKET2COLOR = {"1×H100": "#2a78d6", "2×H100": "#eb6834", "4×H100": "#1baf7a",
    "8×H100": "#eda100", "H100 MIG slice": "#e87ba4"}
FULL_GPU_COUNTS = [1, 2, 4, 8]
# Time-limit buckets in plotting order, with the lightness (HLS) of their color
TIME_BUCKET2LIGHTNESS = {"≤3h": 0.72, "≤12h": 0.56, "≤24h": 0.42, ">24h": 0.28}
# Hues for plots with one color per GPU request and time limit, and markers for time
# limits as a second cue. GPU requests in GPU_BUCKET2TIME_COLORS use its colors, ordered
# by time limit (chosen to be distinct with normal color vision; not colorblind-safe).
# Other GPU requests use CONFIG_PALETTE, in the validated categorical order
GPU_BUCKET2TIME_COLORS = {"4×H100": ["#4fb3f0", "#1f5fd1", "#9437c8", "#e0509b"], # Sky blue, blue, purple, pink
    "8×H100": ["#cfa800", "#ef5f10", "#b0102c", "#8a6a3c"]}                         # Amber, orange, red, brown
CONFIG_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TIME_BUCKET2MARKER = {"≤3h": "o", "≤12h": "s", "≤24h": "^", ">24h": "D"}


def gpu_bucket(job):
    """Returns the job's GPU bucket, or None if it didn't request H100s. Counts between
    buckets are rounded up to the next bucket.
    """
    if job.gpu_type in ("h111", "h122", "h143") or (job.gpu_type or "").startswith("nvidia_h100"):
        return "H100 MIG slice"
    elif job.gpu_type != "h100":
        return None
    num_gpus = next((n for n in FULL_GPU_COUNTS if job.num_gpus <= n), FULL_GPU_COUNTS[-1])
    return f"{num_gpus}×H100"

def as_run_if_long_cancelled(job):
    """Returns [job], or if it belongs to a user in TREAT_CANCELLED_AS_RUN_USERS and was
    cancelled without running after waiting over TREAT_CANCELLED_AS_RUN_HOURS, a copy that
    started when it was cancelled and ran for its full time limit. Returns None for other
    jobs that never ran.
    """
    if job.ran:
        return job
    elif (job.user in TREAT_CANCELLED_AS_RUN_USERS and job.state == "CANCELLED"
        and (job.queue_hours_cancelled or 0) > TREAT_CANCELLED_AS_RUN_HOURS and job.time_limit_hours):
        return dataclasses.replace(job, ran=True, start_time=job.end_time,
            end_time=job.end_time + datetime.timedelta(hours=job.time_limit_hours),
            run_hours=job.time_limit_hours, queue_hours_started=job.queue_hours_cancelled)
    return None

def largest_empty_gap(intervals):
    """Returns (start, end) of the largest stretch not covered by any (low, high) in
    [intervals], considering only stretches between covered values.
    """
    gap, covered_to = (0, 0), None
    for low, high in sorted(intervals):
        if covered_to is not None and low - covered_to > gap[1] - gap[0]:
            gap = (covered_to, low)
        covered_to = high if covered_to is None else max(covered_to, high)
    return gap

def time_bucket(job):
    hours = job.time_limit_hours or 0
    return "≤3h" if hours <= 3 else "≤12h" if hours <= 12 else "≤24h" if hours <= 24 else ">24h"

def bucket_color(gpu, time):
    """Returns the GPU bucket's hue at the darkness of the time-limit bucket."""
    hue, _, saturation = colorsys.rgb_to_hls(*to_rgb(GPU_BUCKET2COLOR[gpu]))
    return colorsys.hls_to_rgb(hue, TIME_BUCKET2LIGHTNESS[time], saturation)

def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--start", type=str, default=DEFAULT_START,
        help=f"Start of the plot in ISO format. Default is {DEFAULT_START}")
    P.add_argument("--db", type=str, default=DEFAULT_DB,
        help=f"JSON database written by GetJobData.py. Default is {DEFAULT_DB}")
    P.add_argument("--only_gpus", type=int, nargs="+", default=None, choices=FULL_GPU_COUNTS,
        help="Only plot jobs requesting these numbers of full H100s. Default is all H100 jobs, including MIG slices")
    P.add_argument("--interval", choices=["week", "day"], default="week",
        help="Group jobs by the week or day they became eligible. Default is week")
    P.add_argument("--block_days", type=int, default=1,
        help="With --interval day, the number of days in each block. Default is 1")
    P.add_argument("--out_dir", type=str, default=osp.dirname(osp.abspath(__file__)),
        help="Folder to save the plot to. Default is this script's folder")
    return P.parse_args()

if __name__ == "__main__":
    args = get_args()
    start = datetime.datetime.fromisoformat(args.start)
    end = datetime.datetime.now().replace(microsecond=0)
    jobs = [j for j in load_jobs(args.db).values() if j.eligible_time is not None and j.eligible_time >= start]
    included_buckets = set(GPU_BUCKET2COLOR) if args.only_gpus is None else {f"{n}×H100" for n in args.only_gpus}
    jobs = [j for j in jobs if gpu_bucket(j) in included_buckets]
    num_treated_as_run = sum(not j.ran for j in jobs if as_run_if_long_cancelled(j) is not None)
    jobs = [as_run_if_long_cancelled(j) for j in jobs]
    jobs = [j for j in jobs if j is not None]

    # Weeks start on Mondays
    def week_of(t): return (t - datetime.timedelta(days=t.weekday())).date()
    first_day = min(j.eligible_time for j in jobs).date()
    def block_of(t):
        return first_day + datetime.timedelta(days=(t.date() - first_day).days // args.block_days * args.block_days)
    group_of = week_of if args.interval == "week" else block_of
    group2jobs = defaultdict(list)
    for j in jobs:
        group2jobs[group_of(j.eligible_time)].append(j)
    if args.interval == "week":
        groups = sorted(group2jobs)
    else: # Include blocks without jobs so the x-axis is evenly spaced in time
        last = max(group2jobs)
        groups = [first_day + datetime.timedelta(days=i) for i in range(0, (last - first_day).days + 1, args.block_days)]
    group_desc = "week" if args.interval == "week" else ("day" if args.block_days == 1 else f"{args.block_days}-day block")
    block_gap = WEEK_GAP if args.interval == "week" else DAY_GAP

    gpu_order, time_order = list(GPU_BUCKET2COLOR), list(TIME_BUCKET2LIGHTNESS)
    legend_buckets = [g for g in gpu_order if g in included_buckets]
    # With few enough GPU requests, give every GPU request and time limit its own hue
    per_config_colors = len(legend_buckets) * len(time_order) <= len(CONFIG_PALETTE)
    all_configs = [(g, t) for g in legend_buckets for t in time_order]
    def config_color(gpu, time):
        if not per_config_colors:
            return bucket_color(gpu, time)
        elif all(g in GPU_BUCKET2TIME_COLORS for g in legend_buckets):
            return to_rgb(GPU_BUCKET2TIME_COLORS[gpu][time_order.index(time)])
        return to_rgb(CONFIG_PALETTE[all_configs.index((gpu, time))])
    def config_key(j): return (gpu_order.index(gpu_bucket(j)), time_order.index(time_bucket(j)))
    xs, bottoms, heights, widths, colors = [], [], [], [], []
    for group_idx, group in enumerate(groups):
        block_start = group_idx * (1 + block_gap)
        if args.interval == "week":
            group_jobs = sorted(group2jobs[group], key=lambda j: (config_key(j), j.eligible_time))
            width = 1 / len(group_jobs)
            group_xs = [block_start + (idx + 0.5) * width for idx in range(len(group_jobs))]
            alpha = 1.0
        else:
            group_jobs = group2jobs[group]
            day_configs = sorted({config_key(j) for j in group_jobs})
            width = 1 / max(1, len(day_configs))
            group_xs = [block_start + (day_configs.index(config_key(j)) + 0.5) * width for j in group_jobs]
            alpha = DAY_ALPHA
        for x,j in zip(group_xs, group_jobs):
            xs.append(x)
            bottoms.append(j.queue_hours_started)
            heights.append(j.run_hours)
            widths.append(width)
            colors.append((*config_color(gpu_bucket(j), time_bucket(j)), alpha))

    # For daily plots, a line through the mean wait of each block's jobs at the block's
    # center, per GPU request and time limit if they have their own colors, else per GPU
    # request. Blocks without such jobs are NaN, breaking the line
    def line_key(j): return (gpu_bucket(j), time_bucket(j)) if per_config_colors else gpu_bucket(j)
    line_keys = all_configs if per_config_colors else legend_buckets
    key2mean_line = dict()
    if args.interval == "day":
        group_key2waits = defaultdict(list)
        for j in jobs:
            group_key2waits[(group_of(j.eligible_time), line_key(j))].append(j.queue_hours_started)
        for key in [k for k in line_keys if any(k == k_ for _,k_ in group_key2waits)]:
            waits = [group_key2waits.get((group, key)) for group in groups]
            key2mean_line[key] = ([i * (1 + block_gap) + 0.5 for i in range(len(groups))],
                [sum(w) / len(w) if w else float("nan") for w in waits])
    def mean_line_color(key): return config_color(*key) if per_config_colors else bucket_color(key, "≤24h")
    def mean_line_style(key):
        return dict(lw=2, marker=TIME_BUCKET2MARKER[key[1]] if per_config_colors else "o", ms=5, zorder=3,
            path_effects=[path_effects.withStroke(linewidth=4, foreground=SURFACE)])

    # Break the y-axis across its largest empty stretch if that's big enough, keeping both
    # panels at the same hours per inch so outliers stay in view without squashing the rest
    fig_width = 16 if args.interval == "week" else DAY_FIG_WIDTH
    tops = [b + h for b,h in zip(bottoms, heights)]
    gap_start, gap_end = largest_empty_gap(list(zip(bottoms, tops)))
    use_break = gap_end - gap_start >= MIN_BREAK_FRAC * max(tops)
    if use_break:
        pad = 0.02 * gap_start
        lower_ylim, upper_ylim = (0, gap_start + pad), (gap_end - pad, max(tops) + pad)
        fig, (ax_upper, ax) = plt.subplots(2, 1, sharex=True, figsize=(fig_width, 8), facecolor=SURFACE,
            gridspec_kw=dict(height_ratios=[upper_ylim[1] - upper_ylim[0], lower_ylim[1] - lower_ylim[0]], hspace=0.06))
        axes = (ax_upper, ax)
    else:
        lower_ylim = (0, max(tops) * 1.02)
        fig, ax = plt.subplots(figsize=(fig_width, 8), facecolor=SURFACE)
        ax_upper, axes = ax, (ax,)

    for a in axes:
        a.set_facecolor(SURFACE)
        # Shade alternate weeks (for single days) or alternate blocks so they're easy to tell apart
        group_idxs = list(range(len(groups)))
        first_monday = week_of(datetime.datetime.combine(groups[0], datetime.time()))
        shaded = [i for i in group_idxs if ((groups[i] - first_monday).days // 7) % 2 == 0] \
            if args.interval == "day" and args.block_days == 1 else group_idxs[::2]
        for i in shaded:
            block_start = i * (1 + block_gap)
            a.axvspan(block_start - block_gap / 2, block_start + 1 + block_gap / 2, color=GRID, alpha=0.35, lw=0, zorder=0)
        # Bars are often narrower than a pixel; without antialiasing each still draws visibly
        a.bar(xs, heights, bottom=bottoms, width=widths, color=colors, linewidth=0, antialiased=False, zorder=2)
        for key, (line_xs, line_ys) in key2mean_line.items():
            a.plot(line_xs, line_ys, color=mean_line_color(key), **mean_line_style(key))
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.spines["right"].set_visible(False)
        a.spines["left"].set_color(GRID)
        a.tick_params(colors=MUTED)
        a.yaxis.set_major_locator(MultipleLocator(48))
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylim(*lower_ylim)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    if use_break:
        ax_upper.set_ylim(*upper_ylim)
        ax_upper.yaxis.set_major_locator(MultipleLocator(12))
        # Hide the spines at the break and draw diagonal break marks on the y-axis
        ax_upper.spines["bottom"].set_visible(False)
        ax_upper.spines["top"].set_visible(False)
        ax_upper.tick_params(axis="x", bottom=False)
        marks = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=10, linestyle="none", color=MUTED, mec=MUTED, mew=1, clip_on=False)
        ax_upper.plot([0], [0], transform=ax_upper.transAxes, **marks)
        ax.plot([0], [1], transform=ax.transAxes, **marks)

    ax.set_xlim(-block_gap, len(groups) * (1 + block_gap))
    if args.interval == "week":
        ax.set_xticks([i * (1 + block_gap) + 0.5 for i in range(len(groups))])
        ax.set_xticklabels([f"{w:%Y-%m-%d}\n({len(group2jobs[w])} jobs)" for w in groups], rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Week the job became eligible (jobs side by side, sorted by GPU request, then time limit)", color=INK)
    elif args.block_days == 1: # Label Mondays
        mondays = [i for i,d in enumerate(groups) if d.weekday() == 0]
        ax.set_xticks([i * (1 + block_gap) for i in mondays])
        ax.set_xticklabels([f"{groups[i]:%Y-%m-%d}" for i in mondays], rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Day the job became eligible (one slice per GPU request and time limit present that day; "
            "overlapping jobs build up opacity). Ticks mark Mondays", color=INK)
    else: # Label every block with its first day
        ax.set_xticks([i * (1 + block_gap) + 0.5 for i in range(len(groups))])
        ax.set_xticklabels([f"{g:%Y-%m-%d}" for g in groups], rotation=45, ha="right", fontsize=7)
        ax.set_xlabel(f"{args.block_days}-day block the job became eligible, labeled by its first day (one slice per GPU request "
            "and time limit present in the block; overlapping jobs build up opacity)", color=INK)
    fig.supylabel("Hours since eligible", color=INK, fontsize=10, x=0.085)
    jobs_desc = "" if args.only_gpus is None else " (" + ", ".join(f"{n}×H100" for n in sorted(args.only_gpus)) + " only)"
    ax_upper.set_title(f"rrg-keli_gpu jobs{jobs_desc} by {group_desc}: time queued and run time, by GPU request and time limit ({start.date()} to {end.date()})\n"
        + ("Each bar spans wait to wait + runtime; color is GPU request and time limit; marker shape is time limit. " if per_config_colors
            else "Each bar spans wait to wait + runtime; hue is GPU request, darkness is time limit (darker is longer). ")
        + (f"Y-axis broken between {gap_start:.0f}h and {gap_end:.0f}h, where no job is" if use_break else ""),
        color=INK, loc="left", fontsize=11)

    ax.text(0.99, 0.98, f"{num_treated_as_run} {', '.join(sorted(TREAT_CANCELLED_AS_RUN_USERS))} jobs cancelled after >{TREAT_CANCELLED_AS_RUN_HOURS}h queued "
        "are drawn as running to their time limit from cancellation",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)

    # One legend column per GPU bucket, one row per time limit
    if per_config_colors and key2mean_line: # Bars and lines share colors, so one legend covers both
        handles = [Line2D([], [], label=f"{g}, {t}", color=mean_line_color((g, t)), **mean_line_style((g, t))) for g,t in all_configs]
        title = f"Bars: jobs. Lines: mean wait of the {group_desc}'s jobs"
    else:
        handles = [Patch(color=config_color(g, t), label=f"{g}, {t}") for g,t in all_configs]
        title = None
    bucket_legend = ax.legend(handles=handles, ncol=len(legend_buckets), loc="upper center", bbox_to_anchor=(0.5, -0.2),
        frameon=False, fontsize=8, labelcolor=INK, columnspacing=1.2, title=title, title_fontsize=8)
    if key2mean_line and not per_config_colors: # In its own legend so it doesn't disturb the bucket grid
        ax.add_artist(bucket_legend)
        ax.legend(handles=[Line2D([], [], color=mean_line_color(g), label=f"{g}: mean wait of the {group_desc}'s jobs", **mean_line_style(g))
            for g in key2mean_line], loc="upper left", bbox_to_anchor=(0, -0.2), frameon=False, fontsize=8, labelcolor=INK)

    suffix = "" if args.only_gpus is None else "_" + "_".join(f"{n}x" for n in sorted(args.only_gpus)) + "H100"
    prefix = "weekly" if args.interval == "week" else ("daily" if args.block_days == 1 else f"{args.block_days}day")
    out = osp.join(args.out_dir, f"{prefix}_waits{suffix}.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight", bbox_extra_artists=fig.get_default_bbox_extra_artists() + [bucket_legend])
    twrite(f"Saved plot of {len(jobs)} jobs ({num_treated_as_run} cancelled jobs treated as run) in {len(groups)} {group_desc}s to {out}")
