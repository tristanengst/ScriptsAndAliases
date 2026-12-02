import argparse
from collections import defaultdict
import glob
import os
import os.path as osp
import re
import subprocess

import UtilsBase
from UtilsBase import twrite
from UserConfig import cluster2accounts

def is_apex():
    """Returns whether a user is a member of APEX lab. This can confer extra
    functionality that can't be put online. Hardcoded.
    """
    import grp
    groups = [grp.getgrgid(g).gr_name for g in os.getgroups()]

    if is_cc() and any([g in ["rrg-keli", "def-keli", "aip-keli"] for g in groups]):
        return True
    elif is_solar() and any([g in ["cs-apex"] for g in groups]):
        return True
    elif (osp.exists("/NAS/ScriptsAndAliasesExtra")
        or osp.exists("/localscratch/ScriptsAndAliasesExtra")
        or osp.exists(osp.expanduser("~/ScriptsAndAliasesExtra"))):
        return True
    else:
        return False

def get_cluster_type():
    """Returns a string for special host types, or None if they are not recognized."""
    h = os.uname()[1]
    if "nibi" in h:
        return "nibi"
    elif h.startswith("vulcan") or h.startswith("rack"):
        return "vulcan"
    elif h.startswith("klogin") or h.startswith("kn"):
        return "killarney"
    elif h.startswith("tamia") or h.startswith("tc") or h.startswith("tg"):
        return "tamia"
    elif "trig" in h or "trillium" in h:
        return "trillium"
    elif h.startswith("fc") or h.startswith("login"):
        return "fir"
    elif h.startswith("rorqual") or h.startswith("rq") or h.startswith("rg") or h.startswith("rl"):
        return "rorqual"
    elif h.startswith("narval") or h.startswith("ng"):
        return "narval"
    elif h.startswith("cedar") or h.startswith("cdr"):
        return "cedar"
    elif h.startswith("beluga") or h.startswith("bg"):
        return "beluga"
    elif h.startswith("gra-") or h.startswith("gra") or h.startswith("gr"):
        return "graham"
    elif h.startswith("cs-star") or (h.startswith("cs-v") and not h.endswith("21")):
        return "solar"
    else:
        h_ = "-".join(h.split("-")[:2])
        return os.environ.get("CLUSTER_TYPE", "apex")

def is_solar(): return get_cluster_type() in ["solar"]
def is_cc(): return get_cluster_type() in ["nibi", "narval", "cedar", "beluga", "graham", "rorqual", "trillium", "fir", "vulcan", "killarney", "tamia"]
def is_apex_cluster(): return get_cluster_type() in ["apex"] # APEX workstations and servers, SLURM or not (SLURM/README.md)
def is_slurm(): return is_solar() or is_cc()
def is_workstation(): return not is_solar() and not is_cc()

cluster2info = dict(
    nibi=dict(accounts=cluster2accounts.get("nibi",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    trillium=dict(accounts=cluster2accounts.get("trillium",[]), conf_file=None, partitions_startswith=["compute", "compute_full_node"]),
    fir=dict(accounts=cluster2accounts.get("fir",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    rorqual=dict(accounts=cluster2accounts.get("rorqual",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    narval=dict(accounts=cluster2accounts.get("narval",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    cedar=dict(accounts=cluster2accounts.get("cedar",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    beluga=dict(accounts=cluster2accounts.get("beluga",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    vulcan=dict(accounts=cluster2accounts.get("vulcan",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    killarney=dict(accounts=cluster2accounts.get("killarney",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase", "interac"]),
    tamia=dict(accounts=cluster2accounts.get("tamia",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["gpubase"]),
    solar=dict(accounts=cluster2accounts.get("solar",[]), conf_file="/etc/slurm/slurm.conf", partitions_startswith=["cs-gpu-research"]),
)
cluster2info = {k: argparse.Namespace(**v) for k,v in cluster2info.items()}

def is_jobid(s):
    """Returns whether [s] is a SLURM job ID.

    True for an all-digit string ("20942478"), an array element ("20942478_1"), and
    the bracket notation squeue prints for not-yet-split array tasks, ranges, and
    lists ("20942478_[3]", "20942478_[3-9]", "20942478_[3-9%2]", "20942478_[1,4,7]").
    """
    _JOBID_RE = re.compile(r"^\d+(_(\d+|\[\d+(-\d+)?(,\d+(-\d+)?)*(%\d+)?\]))?$")
    return isinstance(s, str) and bool(_JOBID_RE.match(s))

def expand_jobid(s):
    """Expands a SLURM job ID into a list of concrete, per-task job IDs.

    A plain ID ("20942478") or a lone array element ("20942478_1") is returned as a
    one-element list, unchanged. The bracket notation squeue prints for not-yet-split
    array tasks is expanded to one "JOBID_TASKID" per task, dropping any "%N"
    simultaneous-task throttle:
        "20942478_[3]"     -> ["20942478_3"]
        "20942478_[3-5]"   -> ["20942478_3", "20942478_4", "20942478_5"]
        "20942478_[1,4,7]" -> ["20942478_1", "20942478_4", "20942478_7"]
        "20942478_[3-9%2]" -> ["20942478_3", ..., "20942478_9"]

    This matters because `scontrol show job 20942478_[3]` is rejected outright, while
    `scontrol show job 20942478` (the base ID) reports *every* task in the array, not
    just the one that was asked for. Raises ValueError if [s] is not a job ID.
    """
    if not is_jobid(s):
        raise ValueError(f"not a job ID: {s!r}")
    if "[" not in s:
        return [s]
    base, spec = s.split("_[", 1)
    spec = spec.rstrip("]").split("%", 1)[0]  # Drop the "%N" throttle, keep the tasks
    tasks = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            tasks.extend(range(int(lo), int(hi) + 1))
        else:
            tasks.append(int(part))
    return [f"{base}_{t}" for t in tasks]

def get_slurm_status(cur_user=False, account=None, verbose=False,
    keys=["jobid", "user", "state", "start_time", "time_left", "elapsed", "time_limit", "gres",
        "nodes", "name", "reason", "account", "partition", "host", "exclude",
        "comment", "submit_time", "eligible_time", "stderr", "stdout", "uid",
        "partition", "dependency", "tres_per_task", "tres_per_node", "tres_per_job", "num_tasks", "script", "workdir"],
    key2sq_format=dict()
    ):
    """Returns a dictionary describing the entire state what's running. Strings are
    not processed or reformatted in any way.

    Args:
    cur_user        -- whether to get results for only the current user's jobs
    account         -- if not None, only show jobs for this account
    keys            -- which keys to include in the output. See
                    https://slurm.schedmd.com/squeue.html for details, but some
                    'uid' is custom
    key2sq_format   -- Additional key2sq_format entries to use with -o formatting in
                        addition to those used in [keys]. Keys whose values have
                        colons in them (eg. 'SubmitTime:64') get -O formatting

    Notes:
    - Some keys must generally be included for sensible results, eg. 'jobid'
    - Some keys require others. In particular, 'uid' requires 'comment'
    """
    import json
    def try_parse_comment(c):
        """Tries to parse the comment [c]."""
        c = c.strip()
        if c.startswith("{") and c.endswith("}"):
            c = c.replace("'", "\"")  # Replace single quotes with double quotes
            try:
                return json.loads(c) | dict(comment=c)
            except json.JSONDecodeError:
                return dict(comment=c)
        else:
            return dict(comment=c)

    def exit_if_squeue_failed(status, sq_output):
        """Exits cleanly if squeue failed (eg. the Slurm controller is unreachable),
        since its error message would otherwise be parsed as a job row."""
        if status != 0:
            raise SystemExit(f"[ERROR] squeue failed (exit code {status}): {sq_output.strip()}")

    # On ComputeCanada, get jobs by account
    if account is None and is_cc():
        accounts = cluster2info[get_cluster_type()].accounts
        result = dict()
        for account in accounts:
            result |= get_slurm_status(cur_user=cur_user, account=account)
        return result

    key2required_keys = defaultdict(list, dict(
        uid=["comment"],
    ))

    def find_required_keys(k):
        """Recursively finds all required keys for key [k]."""
        req_keys = key2required_keys[k]
        extra = [find_required_keys(kr) for kr in req_keys if not kr == k and not kr in keys]
        extra = UtilsBase.flatten(extra) if extra else extra
        return req_keys + extra

    extra_keys = list(set(UtilsBase.flatten([find_required_keys(k) for k in keys])))
    keys += extra_keys

    user_str = "-u $USER" if cur_user else ""
    account_str = f"-A {account}" if account else ""
    # sep = "  |_||_|||_|||||  "
    sep = " | "

    key2sq_format_o = dict(
        jobid=f"%i", # On array jobs, should be like JobArrayID_TaskID, eg. "20942478_1"
        user=f"%u",
        state=f"%T",
        start_time=f"%S",
        time_left=f"%L",
        elapsed=f"%M", # time used so far
        time_limit=f"%l",
        gres=f"%b",
        nodes=f"%D",
        name=f"%j",
        reason=f"%r",
        account=f"%a",
        partition=f"%P",
        host=f"%N",
        exclude=f"%x",
        comment=f"%k",
        dependency=f"%E",
        script=f"%o",
        workdir=f"%Z", # where the job was submitted from
    )

    key2sq_format_O = dict(
        # "JobArrayID" (not "JobID") so array tasks read as "20942478_1" here, exactly
        # as `-o %i` prints them below -- keeping the two squeue outputs joinable on
        # the raw jobid string. "JobID" would instead give the expanded per-task
        # integer ("20942479"), which matches nothing from the `-o` pass. Both passes
        # also use `-r` so every array task is its own row (never grouped as
        # "20942478_[3-5]").
        jobid="JobArrayID:0",
        submit_time="SubmitTime:0",
        eligible_time="EligibleTime:0",
        stderr="StdErr:0",
        stdout="StdOut:0",
        tres_per_task="tres-per-task:0", # Can work as a fallback for gres
        tres_per_node="tres-per-node:0", # Can work as a fallback for gres
        tres_per_job="tres-per-job:0", # Can work as a fallback for gres
        num_tasks="NumTasks:0",
    )

    key2sq_format_o = {k: v for k,v in key2sq_format_o.items() if k in keys} | {k: v for k,v in key2sq_format.items() if not ":" in v}
    key2sq_format_O = {k: v for k,v in key2sq_format_O.items() if k in keys} | {k: v for k,v in key2sq_format.items() if ":" in v}


    sq_format_str = sep.join(key2sq_format_o.values())
    sq_cmd = f"squeue {user_str} {account_str} -h -r -o \"{sq_format_str}\""
    status, sq = subprocess.getstatusoutput(sq_cmd)
    exit_if_squeue_failed(status, sq)
    sq = sq.strip()

    if verbose:
        print(f"Running command: {sq_cmd}")
        print(f"Output:\n{sq}")
    
    if sq == "":
        twrite(f"[INFO] No jobs found for cur_user={cur_user}, account={account}", cur_user=cur_user, account=account, verbose=verbose)
        return dict()

    jobs = sq.split("\n")
    jobs = [j.strip().split(sep) for j in jobs]
    infos = [dict(list(zip(key2sq_format_o.keys(), j))) for j in jobs]
    job2info = {info["jobid"]: info for info in infos}
    job2info = {j: info | dict(comment=try_parse_comment(info["comment"])) for j,info in job2info.items()} if "comment" in keys else job2info
    job2info = {j: info | dict(uid=info["comment"].get("uid", None)) for j,info in job2info.items()} if "uid" in keys else job2info

    # Possible early exit if no -O formatting keys are needed
    if len(key2sq_format_O) == 0 or list(key2sq_format_O.keys()) == ["jobid"]:
        result = {j: argparse.Namespace(**info) for j,info in job2info.items()}
    
    sep = " , " if get_cluster_type() == "solar1" else sep # TODO: Why is this needed on Solar1 but not other clusters?
    sq_key_str = f"{sep},".join(key2sq_format_O.values())
    sq_cmd = f"squeue {user_str} {account_str} -h -r -O \"{sq_key_str}\""
    status, sq = subprocess.getstatusoutput(sq_cmd)
    exit_if_squeue_failed(status, sq)
    sq = sq.strip()
    if verbose:
        print(f"Running command: {sq_cmd}")
        print(f"Output:\n{sq}")

    
    jobs = sq.split("\n")

    # Hack because Solar's SLURM is different? As of 2026-02-06, maybe no longer needed?
    if is_solar() and False:
        jobs = [j.strip().split()[:len(key2sq_format_O.values())] for j in jobs]
    else:
        jobs = [j.strip().split(sep) for j in jobs]

    jobs = [[j1.strip() for j1 in j] for j in jobs]
    infos = [dict(list(zip(key2sq_format_O.keys(), j))) for j in jobs]
    job2info_ = {info["jobid"]: info for info in infos}

    job2info = {j: info1 | job2info_[j] for j,info1 in job2info.items() if j in job2info_}
    job2info = {j: argparse.Namespace(**info) for j,info in job2info.items()}
    return job2info


def jobid2info_to_uid2jobids(job2info=None):
    """Converts a job2info dictionary to a uid2jobids dictionary."""
    from collections import defaultdict
    job2info = job2info if job2info else get_slurm_status(cur_user=True)

    uid2jobids = defaultdict(list)
    for jobid,info in job2info.items():
        if not info.uid is None:
            uid2jobids[info.uid].append(jobid)
    return dict(uid2jobids)

def get_project_dir(def_or_rrg=None):
    """Returns a path to the user's group's project directory."""
    if is_solar():
        return UserConfig.cluster2project_dirs["solar"][0]
    elif is_cc():
        import grp
        groups = [grp.getgrgid(g).gr_name for g in os.getgroups()]
        project_dirs = [g for g in groups if osp.exists(osp.join("/project", g))]
        if len(project_dirs) == 0:
            raise ValueError(f"Could not find a project directory in the user's groups: {groups}")
        elif len(project_dirs) == 1:
            return project_dirs[0]
        elif len(project_dirs) > 1 and not def_or_rrg is None:
            project_dirs = [p for p in project_dirs if p.startswith(def_or_rrg)]
        else:
            raise NotImplementedError()
    else:
        raise NotImplementedError()
        


def scontrol_query(jobid, *, key):
    """Returns the value of [key] for [jobid]."""



