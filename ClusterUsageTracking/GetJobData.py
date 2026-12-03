"""Builds a database of historical (finished) SLURM jobs for an account using sacct.

Each job attempt is represented as a JobData object, and the collection is stored in a
JSON file so it can be loaded later without re-querying sacct. The JSON file maps keys
of the form "<job_id>:<attempt>" (eg. "16470529:1") to a dict of that JobData's fields.
Times are stored as ISO-format strings.

Usage:
    python GetJobData.py                                  # rrg-keli_gpu since 2026-04-01
    python GetJobData.py --account rrg-keli_gpu --start 2026-04-01 --end now

Loading later:
    from GetJobData import load_jobs
    jobs = load_jobs()                                    # dict (job_id, attempt) -> JobData
    job = jobs[("16470529", 1)]
    tme3_ran = [j for j in jobs.values() if j.user == "tme3" and j.ran]
"""
import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass, fields
import datetime
from functools import lru_cache
import getpass
import json
import os
import os.path as osp
import re
import shlex
import subprocess
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
import MachineInfo
import Utils
from UtilsBase import twrite

DEFAULT_DB = osp.join(osp.dirname(osp.abspath(__file__)), "job_data.json")

# States in which a job is not yet finished. These are skipped. REQUEUED isn't here since
# it marks a finished earlier attempt of a requeued job.
UNFINISHED_STATES = {"PENDING", "RUNNING", "RESIZING", "SUSPENDED"}

# sacct fields to query. SubmitLine must be last since it is the only field that may
# contain newlines; lines without a full set of delimiters continue the previous record.
SACCT_FIELDS = ["JobID", "JobIDRaw", "User", "Account", "Partition", "QOS", "State",
    "Reason", "ExitCode", "Submit", "Eligible", "Start", "End", "ElapsedRaw",
    "TimelimitRaw", "Priority", "NNodes", "ReqCPUS", "ReqMem", "ReqTRES", "AllocTRES",
    "JobName", "WorkDir", "Comment", "SubmitLine"]
SACCT_DELIMITER = "\x1f" # ASCII unit separator, which shouldn't appear in any field

# Matches tme3-style job names, where an 8-character UID precedes a '-<Mon><day>-' date
NAME_UID_REGEX = re.compile(r"-([a-z0-9]{8})-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{1,2}-")


######################################################################################
# Parsing helpers
######################################################################################
def parse_time(s):
    """Returns a datetime from a sacct timestamp, or None if it isn't set."""
    s = s.strip()
    if s in ("", "None", "Unknown"):
        return None
    return datetime.datetime.fromisoformat(s)

def parse_mem_gib(s):
    """Returns memory in GiB from a SLURM memory string like '250G', '500M', '1T'."""
    s = s.strip()
    if s == "":
        return 0.0
    suffix2gib = dict(K=1 / 1024 ** 2, M=1 / 1024, G=1, T=1024, P=1024 ** 2)
    if s[-1].upper() in suffix2gib:
        return float(s[:-1]) * suffix2gib[s[-1].upper()]
    return float(s) / 1024 # SLURM defaults to MiB

def parse_tres(tres):
    """Returns a dict mapping TRES name to its (string) value."""
    return dict(t.split("=", 1) for t in tres.split(",") if "=" in t)

def hours_between(start, end):
    return None if start is None or end is None else (end - start).total_seconds() / 3600

def parse_dependencies(submit_line):
    """Returns (raw dependency string, list of [type, job_id]) from an sbatch command
    line, or (None, []) if it has no dependency. 'singleton' gives [singleton, None].
    Dependencies set with #SBATCH inside the script aren't visible here.
    """
    m = re.search(r"(?:--dependency[= ]|(?<!\S)-d ?)((?:after\w*|singleton)\S*)", submit_line)
    if m is None:
        return None, []
    dependencies = []
    for part in re.split(r"[,?]", m.group(1)):
        dep_type, *job_ids = part.split(":")
        dependencies += [[dep_type, j.split("+")[0]] for j in job_ids] if job_ids else [[dep_type, None]]
    return m.group(1), dependencies

def parse_array_throttle(submit_line):
    """Returns the N in '--array=<spec>%N' from an sbatch command line, or None."""
    m = re.search(r"(?:--array[= ]|(?<!\S)-a ?)\d[\d,:\-]*%(\d+)", submit_line)
    return None if m is None else int(m.group(1))

@lru_cache(maxsize=None)
def read_script_comment(path):
    """Returns the value of the '#SBATCH --comment' line in script [path], or None."""
    try:
        with open(path) as f:
            m = re.search(r"^#SBATCH\s+--comment(?:=|\s+)(.*)$", f.read(), re.M)
    except (OSError, UnicodeDecodeError):
        return None
    if m is None:
        return None
    comment = m.group(1).strip()
    return comment[1:-1] if len(comment) > 1 and comment[0] == comment[-1] and comment[0] in "'\"" else comment

def get_comment(values):
    """Returns the job's comment from sacct, or failing that from the '#SBATCH --comment'
    line of its script. Nibi doesn't store comments in accounting, so the script is
    usually the only source. Only the current user's own scripts are read.
    """
    if values["Comment"]:
        return values["Comment"]
    elif values["User"] != getpass.getuser():
        return None
    try:
        tokens = shlex.split(values["SubmitLine"])
    except ValueError:
        tokens = values["SubmitLine"].split()
    for t in tokens[1:]:
        path = osp.join(values["WorkDir"], t)
        if t.endswith(".sh") and osp.isfile(path) and os.stat(path).st_uid == os.getuid():
            return read_script_comment(path)
    return None

def get_uid(comment, job_name):
    """Returns the 'uid' in a comment of the form "{'uid': ..., ...}", or failing that
    the UID in a tme3-style job name, or None.
    """
    try:
        uid = ast.literal_eval(comment).get("uid") if comment else None
    except (ValueError, SyntaxError, AttributeError, TypeError):
        uid = None
    if uid is None and (m := NAME_UID_REGEX.search(job_name)):
        uid = m.group(1)
    return uid


######################################################################################
# JobData
######################################################################################
@dataclass
class JobData:
    """A single finished job. All times are datetimes; durations are hours.

    Resource fields describe what was REQUESTED (ReqTRES), not what was allocated.
    """
    job_id: str             # eg. '123' or, for an array element, '123_4'
    job_id_raw: str         # Unique numeric ID; dependencies may refer to this
    attempt: int            # 0 for the first attempt, incremented each time the job is requeued
    job_name: str
    user: str
    account: str
    partition: str          # Partition run on if the job started, else all partitions
    qos: str
    state: str              # eg. COMPLETED, TIMEOUT, CANCELLED (the 'by <uid>' is dropped)
    reason: str
    exit_code: str

    submit_time: datetime.datetime
    eligible_time: datetime.datetime | None
    start_time: datetime.datetime | None
    end_time: datetime.datetime | None
    time_limit_hours: float # Last recorded time limit

    nodes: int
    req_cpus: int
    req_mem_gib: float
    req_tres: str           # Raw ReqTRES string, kept for later reprocessing
    gpu_type: str | None    # Alias from MachineInfo, eg. 'h100' or 'h143'
    num_gpus: int           # Total over all nodes
    rgus: float             # max(cpus/cpus_per_rgu, mem/mem_per_rgu, gpus*rgus_per_gpu), or 0 if GPU type unknown
    billing_rgus: float     # SLURM's own billing TRES / 1000; should agree with [rgus]

    priority: int | None    # sacct records only a single priority value per job

    ran: bool
    run_hours: float        # Zero if the job didn't run
    queue_hours: float | None             # Eligible to start, or to end if never started
    queue_hours_started: float | None     # Eligible to start, if the job started
    queue_hours_cancelled: float | None   # Eligible to cancellation, if cancelled before starting

    submit_line: str        # Full sbatch command line
    work_dir: str
    dependency: str | None  # Raw dependency from [submit_line], eg. 'afterany:123'
    dependencies: list      # List of [type, job_id] parsed from [dependency]
    array_job_id: str | None    # For an array element '123_4', '123'
    array_task_id: int | None   # For an array element '123_4', 4. None for a record like
                                # '123_[5-8%1]' of elements cancelled before starting
    array_throttle: int | None  # Max simultaneously running elements, from '--array=...%N'
    comment: str | None     # From sacct, or failing that the script's '#SBATCH --comment'
    uid: str | None         # 'uid' from [comment], or failing that from a tme3-style job name

    @staticmethod
    def from_sacct(values, attempt=0, cluster=None):
        """Returns a JobData from a dict mapping SACCT_FIELDS to sacct output strings.
        [attempt] is the index of this attempt of the job, which may have been requeued.
        """
        cluster = Utils.get_cluster_type() if cluster is None else cluster
        state = values["State"].split()[0] # Drops the 'by <uid>' part of 'CANCELLED by <uid>'
        eligible_time = parse_time(values["Eligible"])
        start_time = parse_time(values["Start"])
        end_time = parse_time(values["End"])
        ran = start_time is not None

        req_tres = values["ReqTRES"]
        tres = parse_tres(req_tres)
        gpu_type, num_gpus = JobData.get_gpu_type_count(tres, cluster)
        req_cpus = int(tres.get("cpu", values["ReqCPUS"] or 0))
        req_mem_gib = parse_mem_gib(tres.get("mem", values["ReqMem"]))

        queue_hours_started = hours_between(eligible_time, start_time) if ran else None
        queue_hours_cancelled = hours_between(eligible_time, end_time) if not ran and state == "CANCELLED" else None
        queue_hours = queue_hours_started if ran else hours_between(eligible_time, end_time)

        dependency, dependencies = parse_dependencies(values["SubmitLine"])
        array_job_id, _, array_task_id = values["JobID"].partition("_")
        comment = get_comment(values)

        return JobData(job_id=values["JobID"],
            job_id_raw=values["JobIDRaw"],
            attempt=attempt,
            job_name=values["JobName"],
            user=values["User"],
            account=values["Account"],
            partition=values["Partition"],
            qos=values["QOS"],
            state=state,
            reason=values["Reason"],
            exit_code=values["ExitCode"],
            submit_time=parse_time(values["Submit"]),
            eligible_time=eligible_time,
            start_time=start_time,
            end_time=end_time,
            time_limit_hours=int(values["TimelimitRaw"]) / 60 if values["TimelimitRaw"].isdigit() else None,
            nodes=int(values["NNodes"] or 0),
            req_cpus=req_cpus,
            req_mem_gib=req_mem_gib,
            req_tres=req_tres,
            gpu_type=gpu_type,
            num_gpus=num_gpus,
            rgus=JobData.compute_rgus(req_cpus, req_mem_gib, gpu_type, num_gpus, cluster),
            billing_rgus=int(tres.get("billing", 0)) / 1000,
            priority=int(values["Priority"]) if values["Priority"].isdigit() else None,
            ran=ran,
            run_hours=int(values["ElapsedRaw"] or 0) / 3600 if ran else 0.0,
            queue_hours=queue_hours,
            queue_hours_started=queue_hours_started,
            queue_hours_cancelled=queue_hours_cancelled,
            submit_line=values["SubmitLine"],
            work_dir=values["WorkDir"],
            dependency=dependency,
            dependencies=dependencies,
            array_job_id=array_job_id if array_task_id else None,
            array_task_id=int(array_task_id) if array_task_id.isdigit() else None,
            array_throttle=parse_array_throttle(values["SubmitLine"]),
            comment=comment,
            uid=get_uid(comment, values["JobName"]))

    @staticmethod
    def get_gpu_type_count(tres, cluster):
        """Returns the (gpu_type alias, total GPU count) requested in parsed TRES [tres].
        ReqTRES gives totals over all nodes, so no per-node multiplication is needed.
        """
        typed = {k.removeprefix("gres/gpu:"): int(v) for k,v in tres.items() if k.startswith("gres/gpu:")}
        if len(typed) > 1:
            twrite(f"[WARNING] Multiple GPU types requested: {typed}. Using the most numerous.")
        if typed:
            gpu_name, num_gpus = max(typed.items(), key=lambda kv: kv[1])
            return MachineInfo.gpu_name2alias.get(gpu_name, gpu_name), num_gpus
        elif int(tres.get("gres/gpu", 0)) > 0:
            return MachineInfo.cluster2node2config[cluster]["default"].gpu_alias, int(tres["gres/gpu"])
        else:
            return None, 0

    @staticmethod
    def compute_rgus(cpus, mem_gib, gpu_type, num_gpus, cluster):
        """Returns the RGUs requested, or 0 if [gpu_type] has no known RGU value."""
        if gpu_type is not None and gpu_type not in MachineInfo.gpu2info:
            twrite(f"[WARNING] GPU type {gpu_type} not in MachineInfo.gpu2info. Setting rgus=0.")
            return 0.0
        resources_per_rgu = MachineInfo.cluster_to_resources_per_rgu(cluster)
        gpu_rgus = 0 if gpu_type is None else num_gpus * MachineInfo.gpu2info[gpu_type].rgus_per_gpu
        return max(cpus / resources_per_rgu.cpus_per_rgu,
            mem_gib / resources_per_rgu.mem_per_rgu,
            gpu_rgus)

    def __repr__(self):
        return f"JobData(job_id={self.job_id}, attempt={self.attempt}, user={self.user}, state={self.state}, gpus={self.num_gpus}x{self.gpu_type}, rgus={self.rgus}, time_limit={self.time_limit_hours}H, queue={self.queue_hours}H, run={self.run_hours:.2f}H)"


######################################################################################
# Getting data from sacct
######################################################################################
def get_jobs_from_sacct(*, account, start, end="now", cluster=None, verbose=0):
    """Returns a list of JobData for every finished job in [account] between [start] and
    [end]. Array job elements and each attempt of a requeued job are returned as
    separate JobData objects.
    """
    cmd = ["sacct", "-X", "-a", "-n", "--parsable2", "--duplicates", f"--delimiter={SACCT_DELIMITER}",
        f"--account={account}", f"--starttime={start}", f"--endtime={end}",
        f"--format={','.join(SACCT_FIELDS)}"]
    if verbose:
        twrite(f"[INFO] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True)

    # A multi-line SubmitLine spills onto lines without a full set of delimiters
    records = []
    for line in result.stdout.splitlines():
        if line.count(SACCT_DELIMITER) >= len(SACCT_FIELDS) - 1 or not records:
            records.append(line)
        else:
            records[-1] += f"\n{line}"

    # sacct lists attempts of a requeued job in chronological order
    jobs, job_id2attempts = [], defaultdict(int)
    for record in records:
        values = dict(zip(SACCT_FIELDS, record.split(SACCT_DELIMITER, len(SACCT_FIELDS) - 1)))
        attempt = job_id2attempts[values["JobID"]]
        job_id2attempts[values["JobID"]] += 1
        if values["State"].split()[0] in UNFINISHED_STATES:
            continue
        jobs.append(JobData.from_sacct(values, attempt=attempt, cluster=cluster))
    return jobs


######################################################################################
# Chains: jobs that run one after another and can be treated as a single job that
# starts when the first link is submitted and runs for the summed runtime of all links.
# These are computed in memory and never saved.
######################################################################################
def get_chain_key(job):
    """Returns the key of the chain [job] belongs to. Jobs share a chain if they have
    the same UID and the same job name before it, if they're 'singleton' jobs with the
    same name, or if they're attempts of the same requeued job. Users are never mixed.
    """
    if job.uid is not None:
        uid_idx = job.job_name.find(job.uid)
        return ("uid", job.user, job.job_name[:uid_idx] if uid_idx >= 0 else job.job_name, job.uid)
    elif any(dep_type == "singleton" for dep_type,_ in job.dependencies):
        return ("singleton", job.user, job.job_name)
    else:
        return ("job", job.user, job.job_id)

def group_into_chains(jobs):
    """Returns a dict mapping chain keys to lists of the JobData in [jobs] in that
    chain, sorted by submit time.
    """
    key2chain = defaultdict(list)
    for j in jobs:
        key2chain[get_chain_key(j)].append(j)
    return {k: sorted(v, key=lambda j: (j.submit_time, j.attempt)) for k,v in key2chain.items()}


######################################################################################
# Database I/O
######################################################################################
def job_key_to_str(key):
    """Returns the JSON key for (job_id, attempt) tuple [key]."""
    job_id, attempt = key
    return f"{job_id}:{attempt}"

def str_to_job_key(s):
    """Returns the (job_id, attempt) tuple for JSON key [s]."""
    job_id, attempt = s.rsplit(":", 1)
    return job_id, int(attempt)

def job_to_dict(job):
    return {f.name: (v.isoformat() if isinstance(v, datetime.datetime) else v)
        for f in fields(JobData) for v in [getattr(job, f.name)]}

def dict_to_job(d):
    return JobData(**{f.name: (datetime.datetime.fromisoformat(d[f.name]) if "datetime" in str(f.type) and d[f.name] is not None else d[f.name])
        for f in fields(JobData)})

def save_jobs(jobs, db=DEFAULT_DB):
    """Saves [jobs] to JSON file [db]. Jobs already in [db] are kept, except that any
    with the same (job_id, attempt) as one in [jobs] are replaced.
    """
    key2job_dict = json.load(open(db)) if osp.exists(db) else dict()
    key2job_dict |= {job_key_to_str((j.job_id, j.attempt)): job_to_dict(j) for j in jobs}

    # Write to a temporary file first so an interrupted write can't corrupt [db]
    with open(f"{db}.tmp", "w") as f:
        json.dump(key2job_dict, f, indent=2)
    os.replace(f"{db}.tmp", db)

def load_jobs(db=DEFAULT_DB):
    """Returns a dict mapping (job_id, attempt) to JobData from JSON file [db]."""
    with open(db) as f:
        key2job_dict = json.load(f)
    return {str_to_job_key(k): dict_to_job(v) for k,v in key2job_dict.items()}


def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--account", type=str, default="rrg-keli_gpu",
        help="Account to get jobs for")
    P.add_argument("--start", type=str, default="2026-04-01",
        help="Start date in YYYY-MM-DD format")
    P.add_argument("--end", type=str, default="now",
        help="End date in YYYY-MM-DD format, or 'now'")
    P.add_argument("--db", type=str, default=DEFAULT_DB,
        help=f"JSON file to write to. Default is {DEFAULT_DB}")
    P.add_argument("-v", "--verbose", action="count", default=0)
    return P.parse_args()

if __name__ == "__main__":
    args = get_args()
    jobs = get_jobs_from_sacct(account=args.account, start=args.start, end=args.end, verbose=args.verbose)
    save_jobs(jobs, db=args.db)

    rgu_mismatches = [j for j in jobs if j.rgus > 0 and abs(j.rgus - j.billing_rgus) > 0.05]
    twrite(f"Saved {len(jobs)} finished jobs to {args.db}")
    twrite(f"Earliest submit time: {min(j.submit_time for j in jobs) if jobs else None}")
    twrite(f"Jobs that ran: {sum(j.ran for j in jobs)} | never ran: {sum(not j.ran for j in jobs)}")
    twrite(f"Jobs where computed RGUs differ from SLURM billing: {len(rgu_mismatches)}")
    for j in rgu_mismatches[:10]:
        twrite(f"  {j.job_id}: rgus={j.rgus:.2f} billing_rgus={j.billing_rgus:.2f} tres={j.req_tres}")
