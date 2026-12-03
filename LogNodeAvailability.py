#!/usr/bin/env python3
"""Logs how many H100 and H100 MIG nodes are available to a JSON database. Meant to be run
periodically, eg. hourly from cron over ssh, like LogSLURMState.py.

A node is available iff we could run on it if its currently running jobs ended right now.
Allocated/mixed/completing/planned nodes are available, as are powered-down or rebooting
nodes, since SLURM brings those up for a job by itself. Nodes that are down,
draining/drained, failing, not responding, invalid, in an error state, FUTURE, or in an
active maintenance or other reservation are unavailable. Reservations count as unavailable
because we don't get reserved nodes; SLURM only flags a node as reserved while the
reservation is active, so scheduled ones don't count until they start.

The database layout matches LogSLURMState.py: one JSON file per UTC day (by default
node_availability_2026-11-18.json), each a dict mapping f"{timestamp}{_key_suffix}" to a
record like
    {"timestamp": "2026-11-18-17-00-03", "key_suffix": "",
     "h100": {"available": 28, "unavailable": 1, "total": 29,
              "nodes": {"g1": {"state": ["MIXED", "PLANNED"], "available": true}, ...,
                        "g4": {"state": ["DOWN", "DRAIN"], "available": false,
                               "reason": "Issue #1271. ..."}}},
     "h100_mig": {...}}

Usage:
    python3 LogNodeAvailability.py
    python3 LogNodeAvailability.py --database_path /path/to/db --no_nodes
"""
import argparse
import datetime
import json
import os.path as osp
import re
import subprocess

import UtilsBase
from UtilsBase import twrite
from LogSLURMState import log_record

# State flags that mean we couldn't run on a node even if its current jobs ended now.
# Anything not here (IDLE, ALLOCATED, MIXED, COMPLETING, PLANNED, POWER*, REBOOT_*, ...)
# doesn't stop us. DRAIN covers both draining and drained nodes. scontrol --json spells the
# maintenance flag MAINTENANCE while plain scontrol shows MAINT, so both are listed.
UNAVAILABLE_STATES = {"DOWN", "DRAIN", "FAIL", "NOT_RESPONDING", "INVALID", "INVALID_REG",
    "ERROR", "FUTURE", "MAINTENANCE", "MAINT", "RESERVED"}

# GPU GRES names look like 'h100' for whole GPUs and eg. 'nvidia_h100_80gb_hbm3_3g.40gb' for
# MIG slices, which have an '<n>g.<m>gb' profile suffix
MIG_PROFILE_RE = re.compile(r"\d+g\.\d+gb$")

def node2gpu_types(node):
    """Returns the set of GPU GRES names configured on [node], a dict from scontrol --json."""
    return {m.group(1) for m in re.finditer(r"gres/gpu:([^=,]+)=", node.get("tres", ""))}

def node_category(node):
    """Returns 'h100', 'h100_mig', or None for [node]."""
    gpu_types = [g for g in node2gpu_types(node) if "h100" in g.lower()]
    if len(gpu_types) == 0:
        return None
    elif any(MIG_PROFILE_RE.search(g) for g in gpu_types):
        return "h100_mig"
    else:
        return "h100"

def get_node_availability(include_nodes=True, verbose=True):
    """Returns a dict mapping 'h100' and 'h100_mig' to availability summaries."""
    cmd = ["scontrol", "show", "nodes", "--json"]
    if verbose:
        print(f"Running {' '.join(cmd)}")
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120).stdout
    nodes = json.loads(out)["nodes"]

    result = {c: dict(available=0, unavailable=0, total=0, nodes=dict()) for c in ["h100", "h100_mig"]}
    def natural_key(name): return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]
    for node in sorted(nodes, key=lambda n: natural_key(n["name"])):
        category = node_category(node)
        if category is None:
            continue
        states = list(node["state"])
        available = not any(s in UNAVAILABLE_STATES for s in states)
        result[category]["total"] += 1
        result[category]["available" if available else "unavailable"] += 1
        if include_nodes:
            node_record = dict(state=states, available=available)
            if not available and node.get("reason"):
                node_record["reason"] = node["reason"]
            result[category]["nodes"][node["name"]] = node_record

    if not include_nodes:
        result = {c: {k: v for k,v in r.items() if not k == "nodes"} for c,r in result.items()}
    return result

def get_args():
    P = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    P.add_argument("--database_path", default="/project/rrg-keli/slurm_tracking",
        help="Directory of the database")
    P.add_argument("--fpath", default=None,
        help="Path to file to log records to if given. If not absolute, relative to --database_path")
    P.add_argument("--key_suffix", default="",
        help="Suffix to add to the key for this record, eg. a hostname or job")
    P.add_argument("--no_nodes", action="store_true",
        help="Log only counts, not per-node states")
    P.add_argument("--dry_run", action="store_true",
        help="Print the record without writing it")
    args = P.parse_args()

    timestamp_dt = datetime.datetime.now(datetime.timezone.utc)
    timestamp = timestamp_dt.strftime("%Y-%m-%d-%H-%M-%S")
    timestamp_fp = timestamp_dt.strftime("%Y-%m-%d")
    fpath = args.fpath if args.fpath else f"node_availability_{timestamp_fp}.json"
    fpath = osp.join(args.database_path, fpath) if not osp.isabs(fpath) else fpath
    return UtilsBase.updated_namespace(args, timestamp=timestamp, fpath=fpath)


if __name__ == "__main__":
    args = get_args()
    record = get_node_availability(include_nodes=not args.no_nodes)
    summary = {c: f"{r['available']}/{r['total']}" for c,r in record.items()}

    if args.dry_run:
        twrite(json.dumps(record, indent=2))
        twrite(f"Available nodes: {summary} (dry run, not written)")
    else:
        key = log_record(args=args, record=record)
        twrite(f"Logged {key} to {args.fpath}: available nodes {summary}")
