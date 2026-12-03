"""Finds times when an account had GPU jobs queued but none started because the cluster
was down, ie. no GPU job from anyone started.

The whole algorithm is "mark hours in which some job was queued, and hours in which some
job started or was running; quiet windows are runs of hours with the first but not the
second". A job counts as queued from its Eligible time (so time held by a dependency or
--begin is excluded). This is done twice to keep the load on slurmdbd small:
1. Candidates: quiet windows using only the account's own GPU jobs.
2. Outages: quiet windows within each candidate using every user's GPU jobs.

With --downtimes, it instead finds cluster downtimes: runs of hours in which no GPU job
from anyone started. This needs every GPU job's start time, which is fetched one day at
a time and cached in --cache_dir so later runs only query days not yet seen.

GPU partitions are those in slurm.conf whose names start with 'gpu'.

Usage:
    python FindOutages.py --candidates_only                   # Stage 1 only
    python FindOutages.py --min_gap_hours 8                   # Both stages
    python FindOutages.py --downtimes --min_gap_hours 24      # Cluster downtimes
"""
import argparse
from collections import defaultdict
import datetime
import math
import os
import os.path as osp
import re
import subprocess
import sys

import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from UtilsBase import twrite

SLURM_CONF = "/etc/slurm/slurm.conf"

def get_gpu_partitions(slurm_conf=SLURM_CONF):
    """Returns the names of partitions in [slurm_conf] that start with 'gpu'."""
    with open(slurm_conf) as f:
        return sorted(set(re.findall(r"^PartitionName=(gpu\S*)", f.read(), re.M)))

def parse_time(s):
    """Returns a datetime from a sacct timestamp, or None if it isn't set."""
    s = s.strip()
    return None if s in ("", "None", "Unknown") else datetime.datetime.fromisoformat(s)

def run_sacct(*, start, end, partitions, fields, account=None, verbose=0):
    """Returns a list of dicts mapping [fields] to parsed times for each job (not step)
    in [partitions] active between [start] and [end]. Each attempt of a requeued job is
    returned separately.
    """
    cmd = ["sacct", "-X", "-a", "-n", "--parsable2", "--duplicates",
        f"--starttime={start:%Y-%m-%dT%H:%M:%S}", f"--endtime={end:%Y-%m-%dT%H:%M:%S}",
        f"--partition={','.join(partitions)}", f"--format={','.join(fields)}"]
    cmd += [] if account is None else [f"--account={account}"]
    if verbose:
        twrite(f"[INFO] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True)
    return [dict(zip(fields, map(parse_time, l.split("|")))) for l in result.stdout.splitlines() if l]

def get_windows(mask, *, start, end, hour, min_gap):
    """Returns the (start, end) windows at least [min_gap] long made of runs of hours in
    which boolean tensor [mask] is True, where hour i begins at [start] + i * [hour].
    """
    # Windows begin where [mask] goes 0 -> 1 and end where it goes 1 -> 0
    changes = torch.cat([torch.zeros(1, dtype=torch.int), mask.int(), torch.zeros(1, dtype=torch.int)]).diff()
    windows = [(start + int(s) * hour, min(end, start + int(e) * hour))
        for s, e in zip(torch.where(changes == 1)[0], torch.where(changes == -1)[0])]
    return [(s, e) for s, e in windows if e - s >= min_gap]

def get_quiet_windows(*, start, end, partitions, min_gap, account=None, verbose=0):
    """Returns windows at least [min_gap] long between [start] and [end] in which
    [account] (or anyone, if None) had an eligible job queued in [partitions] but none
    of its jobs started or were running. Windows are made of whole hours.
    """
    jobs = run_sacct(start=start, end=end, partitions=partitions, account=account,
        fields=["Eligible", "Start", "End"], verbose=verbose)
    jobs = sorted([j for j in jobs if j["Eligible"] is not None], key=lambda j: j["Eligible"])
    # A job ends when it really ended or was cancelled, or now if it's still pending or running
    now = datetime.datetime.now().replace(microsecond=0)
    jobs = [j | {"End": j["End"] or now} for j in jobs]
    hour = datetime.timedelta(hours=1)

    twrite(jobs=jobs)

    hours = [start + i * hour for i in range(math.ceil((end - start) / hour))]
    def hours_overlapping(a, b):
        """Returns the hours overlapping [a, b), with at least one hour."""
        i = max(0, math.floor((a - start) / hour))
        return hours[i:max(i + 1, math.ceil((b - start) / hour))]

    # Map each hour to the jobs queued in it (from Eligible until they started or ended)
    # and to the jobs that started or were running in it (from Start to End)
    hour2eligible, hour2running = defaultdict(list), defaultdict(list)
    for j in jobs:
        if j["Eligible"] < (j["Start"] or j["End"]):
            for t in hours_overlapping(j["Eligible"], j["Start"] or j["End"]):
                hour2eligible[t].append(j)
        if j["Start"] is not None:
            for t in hours_overlapping(j["Start"], j["End"]):
                hour2running[t].append(j)

    eligible = torch.tensor([len(hour2eligible[t]) > 0 for t in hours])
    running = torch.tensor([len(hour2running[t]) > 0 for t in hours])

    if verbose:
        twrite(f"[INFO] {start} -> {end}: {len(jobs)} jobs")
    return get_windows(eligible & ~running, start=start, end=end, hour=hour, min_gap=min_gap)

def get_starts(*, start, end, partitions, cache_dir, verbose=0):
    """Returns the start times of every job in [partitions] that started between [start]
    and [end]. These are fetched one day at a time, and each day that is over is saved
    to [cache_dir] as a file of start times so it never needs to be queried again.
    """
    os.makedirs(cache_dir, exist_ok=True)
    now = datetime.datetime.now().replace(microsecond=0)
    starts = []
    first_day = datetime.datetime.combine(start.date(), datetime.time())
    for d in range(math.ceil((end - first_day) / datetime.timedelta(days=1))):
        day = first_day + datetime.timedelta(days=d)
        path = osp.join(cache_dir, f"{day:%Y-%m-%d}.txt")
        if osp.exists(path):
            with open(path) as f:
                day_starts = [datetime.datetime.fromisoformat(l) for l in f.read().split()]
        else:
            next_day = day + datetime.timedelta(days=1)
            jobs = run_sacct(start=day, end=min(next_day, now), partitions=partitions,
                fields=["Start"], verbose=verbose)
            day_starts = sorted(j["Start"] for j in jobs if j["Start"] is not None and day <= j["Start"] < next_day)
            if next_day <= now:
                with open(f"{path}.tmp", "w") as f:
                    f.write("\n".join(t.isoformat() for t in day_starts))
                os.replace(f"{path}.tmp", path)
            if verbose:
                twrite(f"[INFO] {day:%Y-%m-%d}: {len(day_starts)} jobs started")
        starts += [t for t in day_starts if start <= t < end]
    return starts

def get_downtimes(*, start, end, partitions, min_gap, cache_dir, verbose=0):
    """Returns windows at least [min_gap] long between [start] and [end] in which no job
    from anyone started in [partitions]. Windows are made of whole hours.
    """
    hour = datetime.timedelta(hours=1)
    hours = [start + i * hour for i in range(math.ceil((end - start) / hour))]
    hour2started = defaultdict(list)
    for t in get_starts(start=start, end=end, partitions=partitions, cache_dir=cache_dir, verbose=verbose):
        hour2started[hours[math.floor((t - start) / hour)]].append(t)
    started = torch.tensor([len(hour2started[t]) > 0 for t in hours])
    return get_windows(~started, start=start, end=end, hour=hour, min_gap=min_gap)

def format_windows(windows):
    return "\n".join(f"  {s:%Y-%m-%d %H:%M} -> {e:%Y-%m-%d %H:%M}  ({(e - s).total_seconds() / 3600:6.1f}h)"
        for s, e in windows)

def count_days(windows):
    """Returns the number of distinct calendar days touched by [windows]."""
    return len({s.date() + datetime.timedelta(days=d) for s, e in windows
        for d in range((e.date() - s.date()).days + 1)})

if __name__ == "__main__":
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("--account", default="rrg-keli_gpu")
    P.add_argument("--start", default="2026-04-01T00:00:00")
    P.add_argument("--end", default="now")
    P.add_argument("--min_gap_hours", type=float, default=8)
    P.add_argument("--candidates_only", action="store_true",
        help="Only find candidate windows from the account's own jobs")
    P.add_argument("--downtimes", action="store_true",
        help="Find times no GPU job from anyone started, instead of the account's outages")
    P.add_argument("--cache_dir", default=osp.join(os.environ.get("SCRATCH", "."), "gpu_job_starts"),
        help="Where --downtimes caches each day's GPU job start times")
    P.add_argument("--verbose", type=int, default=1)
    args = P.parse_args()

    start = datetime.datetime.fromisoformat(args.start)
    end = datetime.datetime.now().replace(microsecond=0) if args.end == "now" else datetime.datetime.fromisoformat(args.end)
    min_gap = datetime.timedelta(hours=args.min_gap_hours)
    partitions = get_gpu_partitions()

    twrite(partitions=partitions)

    if args.downtimes:
        downtimes = get_downtimes(start=start, end=end, partitions=partitions,
            min_gap=min_gap, cache_dir=args.cache_dir, verbose=args.verbose)
        twrite(f"Downtimes ({len(downtimes)} windows, {count_days(downtimes)} days):\n{format_windows(downtimes)}")
        sys.exit(0)

    candidates = get_quiet_windows(account=args.account, start=start, end=end,
        partitions=partitions, min_gap=min_gap, verbose=args.verbose)
    twrite(f"Candidate windows ({len(candidates)} windows, {count_days(candidates)} days, "
        f"{sum((e - s for s, e in candidates), datetime.timedelta()).total_seconds() / 3600:.1f}h):\n{format_windows(candidates)}")

    if not args.candidates_only:
        outages = [w for c_start, c_end in candidates for w in get_quiet_windows(start=c_start,
            end=c_end, partitions=partitions, min_gap=min_gap, verbose=args.verbose)]
        twrite(f"Outages ({len(outages)} windows, {count_days(outages)} days):\n{format_windows(outages)}")
