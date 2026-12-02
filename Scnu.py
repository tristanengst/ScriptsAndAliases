"""Syntactic sugar for `scontrol update NodeName=... State=...` . See SLURM/README.md ("Draining machines") for more info."""
import argparse
import shlex
import subprocess
import sys

import SSHCommunication
from UtilsBase import twrite

if __name__ == "__main__":
    P = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("nodes", nargs="+",
        help="Machine names (A3, S2), as in SSHCommunication.machine2hostname")

    action = P.add_mutually_exclusive_group(required=True)
    action.add_argument("--drain", action="store_true",
        help="State=DRAIN: start no new jobs on the nodes; let running ones finish")
    action.add_argument("--down", action="store_true",
        help="State=DOWN: start no new jobs on the nodes and end running ones (batch jobs are requeued, others cancelled)")
    action.add_argument("--resume", action="store_true",
        help="State=RESUME Reason='': take jobs again, clearing DRAIN, DOWN and the reason")

    P.add_argument("--dry_run", action="store_true",
        help="Print the scontrol command, but don't run it")
    args = P.parse_args()

    nodes = [h.split(".")[0] for n,h in SSHCommunication.machine2hostname.items() if n in args.nodes]

    state = "DRAIN" if args.drain else ("DOWN" if args.down else "RESUME")
    set_time = subprocess.run("TZ=America/Vancouver date '+%Y-%m-%d %H:%M %Z'", shell=True,
        capture_output=True, text=True, check=True).stdout.strip()
    reason = "" if args.resume else f"set {set_time}"
    reason_str = f" Reason={shlex.quote(reason)}"
    cmd = f"scontrol update NodeName={shlex.quote(','.join(nodes))} State={state}{reason_str}"
    if args.dry_run:
        twrite(f"[DRY RUN] Would run command: {cmd}")
        sys.exit(0)

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    output = (result.stdout + result.stderr).strip()
    if result.returncode == 0:
        twrite(f"[INFO] Successfully ran command '{cmd}'")
        _ = twrite(output, time=False, quiet=not output)
    else:
        twrite(f"[WARNING] Command '{cmd}' failed with result: {output}")
        sys.exit(1)
