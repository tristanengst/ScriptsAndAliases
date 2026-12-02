#!/usr/bin/env python3
"""Print wait time, requested walltime, and requested GPUs/CPUs for Slurm job(s).

Usage:
    python3 tools/job_wait.py <jobid>
    python3 tools/job_wait.py <jobid1>,<jobid2>,<jobid3>
"""
import csv
import subprocess
import sys
from datetime import datetime


def hm(dur_str):
    """Format a Slurm duration string ("D-HH:MM:SS" or "HH:MM:SS") as "Hh Mm"."""
    if not dur_str or dur_str in ("Unknown", "None"):
        return "-"
    days = 0
    if "-" in dur_str:
        d, dur_str = dur_str.split("-")
        days = int(d)
    h, m, s = dur_str.split(":")
    total_min = days * 24 * 60 + int(h) * 60 + int(m)
    return f"{total_min // 60}h {total_min % 60}m"


def parse_dt(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S") if s not in ("Unknown", "None", "") else None


def tres_value(tres, key):
    for part in tres.split(","):
        if part.startswith(key + "="):
            return part.split("=", 1)[1]
    return "0"


def main():
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <jobid>[,<jobid>,...]")

    jobids = sys.argv[1]
    out = subprocess.run(
        [
            "sacct", "-j", jobids, "-X", "-P",
            "--format=JobID,JobName%30,Submit,Start,Timelimit,ReqTRES%60",
        ],
        capture_output=True, text=True, check=True,
    ).stdout

    rows = list(csv.DictReader(out.splitlines(), delimiter="|"))
    if not rows:
        sys.exit(f"no jobs found for: {jobids}")

    header = f"{'JobID':<12} {'Wait':>10} {'Requested':>10} {'GPUs':>5} {'CPUs':>5}  JobName"
    print(header)
    for row in rows:
        submit, start = parse_dt(row["Submit"]), parse_dt(row["Start"])
        wait = "-"
        if submit and start:
            mins = int((start - submit).total_seconds() // 60)
            wait = f"{mins // 60}h {mins % 60}m"

        gpus = tres_value(row["ReqTRES"], "gres/gpu")
        cpus = tres_value(row["ReqTRES"], "cpu")

        print(f"{row['JobID']:<12} {wait:>10} {hm(row['Timelimit']):>10} {gpus:>5} {cpus:>5}  {row['JobName']}")


if __name__ == "__main__":
    main()
