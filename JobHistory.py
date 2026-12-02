"""Script for understanding past SLURM job history.
"""
import argparse
import datetime
from functools import cached_property
import os
import os.path as osp
import subprocess

import MachineInfo
import UserConfig
import Utils
import UtilsBase
from UtilsBase import twrite

node2config = MachineInfo.cluster2node2config[Utils.get_cluster_type()]

class JobInfoHistorical:
    """Useful representation of a historical job."""
    def __init__(self, *, account, elapsed_seconds, eligible, end_time, exit_code,
        jobid, nodes, partition, planned, priority, reason, cpus, mem, tres,
        start_time, state, time_limit_minutes, user):
        ##############################################################################
        # Time-related stuff. Some properties are defined below as cached properties:
        # queue     -- time spent in queue in hours as a float
        ##############################################################################
        self.elapsed_seconds = int(elapsed_seconds)

        def format_job_timestamp(t):
            if t.lower().strip() in ["none", "unknown"]:
                return t
            else:
                return UtilsBase.time_stamp_to_datetime(t)
        
        self.eligible_ = eligible.lower().strip()
        self.end_time_ = end_time.lower().strip()
        self.start_time_ = start_time.lower().strip()
        self.eligible = format_job_timestamp(eligible)
        self.end_time = format_job_timestamp(end_time)
        self.start_time = format_job_timestamp(start_time)

        if time_limit_minutes == "" and any([e in jobid for e in ["interactive", "extern", "batch"]]):
            self.time_limit_minutes = 60 * 3 # Assume 4 hour time limit for interactive jobs with no time limit specified. This is a total guess.
        elif not UtilsBase.is_numeric(time_limit_minutes):
            twrite(f"[WARNING] job {jobid} has non-numeric time_limit_minutes={time_limit_minutes}. Setting time_limit_minutes to 0.")
            self.time_limit_minutes = 0
            assert 0
        else:
            self.time_limit_minutes = time_limit_minutes
        self.time_limit = UtilsBase.unit_conversion(int(self.time_limit_minutes), "minutes -> hours")


        ##############################################################################
        # Requested compute. Some properties here are set as cached properties below
        # mem       -- memory in GB as a float
        # mem_raw   -- memory in bytes as a float
        # gpu_type  -- inferred GPU type
        # gpus      -- number of GPUs (not per node, total)
        # node_frac -- fraction of a node used
        # full_node -- whether the job uses a full node or not
        # rgus      -- RGUs consumed by the job
        # rgu_days  -- RGUs * (time_limit in days)
        ##############################################################################
        self.tres = tres
        self.nodes = int(nodes) if nodes else 0
        self.cpus = int(cpus) if cpus else 0
        self.mem_ = mem

        ##############################################################################
        # Metadata
        ##############################################################################
        self.account = account
        self.exit_code = exit_code
        self.jobid = jobid
        self.partition = partition
        self.partition_list = partition.split(",") if partition else []
        self.planned = planned
        self.priority = priority
        self.reason = reason.lower()
        self.state = state.lower()
        self.user = user

    @cached_property
    def mem(self): return UtilsBase.unit_conversion(self.mem_raw, target="G")
    
    @cached_property
    def mem_raw(self): return UtilsBase.try_make_number(self.mem_, suffixes=True)

    @cached_property
    def gpu_type(self): return self.gpu_type_count[0]
    
    @cached_property
    def gpus(self): return self.gpu_type_count[1]

    @cached_property
    def gpu_type_count(self):
        if self.tres is None or self.tres == "":
            return None, 0
        else:
            gpu_count = None
            gpu_type = None
            gpu_entries = self.tres.split(",")
            
            for ge in gpu_entries:
                if UtilsBase.is_numeric(ge.replace("gres/gpu:", "")):
                    gpu_count_ = int(ge.replace("gres/gpu:", ""))
                    if gpu_count is not None and not gpu_count == gpu_count_:
                        twrite(f"[WARING] job={self.jobid} has multiple gpu entries in tres with different gpu counts: {gpu_count} vs {gpu_count_}. This is unexpected, so using the larger gpu count. tres={self.tres}")
                    else:
                        gpu_count = gpu_count_
                elif ge.startswith("gres/gpu:"):
                    gpu_type_count = ge.replace("gres/gpu:", "")
                    if "=" in gpu_type_count:
                        gpu_type_, gpu_count_ = gpu_type_count.split("=")
                        gpu_count_ = int(gpu_count_)
                        gpu_type = MachineInfo.gpu_name2alias.get(gpu_type_.strip(), gpu_type_.strip())
                        gpu_count = gpu_count_
                    else:
                        raise NotImplementedError(f"Unexpected format for gpu entry in tres: {ge} in job {self.jobid} tres={self.tres}.")
                else:
                    continue
        
        gpu_type = node2config["default"] if gpu_count and gpu_type is None else gpu_type
        gpu_count = gpu_count * self.nodes
        return gpu_type, gpu_count

    @cached_property
    def node_frac(self):
        if self.full_node:
            return self.nodes
        else:
            node_config = node2config.get(self.gpu_type, node2config["default"])
            gpu_frac = (self.gpus / node_config["gpus_per_node"]) * node_config["gpu_frac"]
            mem_frac = self.mem / (node_config["gpus_per_node"] * node_config["mem_per_gpu"])
            cpu_frac = self.cpus / (node_config["gpus_per_node"] * node_config["cpus_per_gpu"])
            return max(gpu_frac, mem_frac, cpu_frac)
        

    @cached_property
    def queue(self):
        """Returns the queue time in hours."""
        try:
            # CASE 1: job ran for a bit, so it should have a valid start time
            if (self.elapsed_seconds > 0 or self.state in ["completed", "failed", "cancelled"]) and not self.start_time_ in ["none", "unknown"]:
                s = datetime.datetime.fromisoformat(self.start_time_)
            # CASE 2: job never ran, but has a valid end time. This indicates when it was
            # cancelled.
            elif self.elapsed_seconds == 0 and self.state.startswith("cancelled"):
                try:
                    s = datetime.datetime.fromisoformat(self.end_time_)
                    
                except Exception as e:
                    twrite(f"[WARNING] job {self.jobid} BAD", end_time_=self.end_time_, state=self.state, elapsed_seconds=self.elapsed_seconds, reason=self.reason)
                    assert 0
                    
            
            # CASE 3: job is pending and has no start time, so use the current time as the end of the queue time
            elif self.state == "pending":
                s = datetime.datetime.now()

            # CASE 4: job isn't queuing for some reason, eg. dependency
            elif self.reason.startswith("dependency"):
                return None
            
            
            # elif not self.start_time_ in ["none", "unknown"] and not self.end_time_ in ["none", "unknown"]:
            #     try:
            #         s = datetime.datetime.fromtimestamp(self.start_time_)
            #     except Exception as e:
            #         twrite(f"[WARNING] job {self.jobid} BAD start_time={self.start_time_} end_time={self.end_time_}. Setting queue time to None. Error: {e}")
            #         assert 0


            # elif self.state_explained == "cancelled_before_start":
            #     s = datetime.datetime.fromtimestamp(self.end_time_)
            # elif self.reason == "pending":
            #     s = datetime.datetime.now()
            # elif self.reason.startswith("dependency"):
            #     return None
            # elif self.state_explained == "complete":
            #     twrite("=------------", state_time_=self.start_time_, jobid=self.jobid, state=self.state, reason=self.reason, elapsed_seconds=self.elapsed_seconds)
            #     s = datetime.datetime.fromtimestamp(self.start_time_)
            else:
                raise NotImplementedError()

        except:
            # twrite(f"[WARNING] job {self.jobid} BAD", start_time_=self.start_time_, start_time=self.start_time, end_time=self.end_time, state=self.state, reason=self.reason, elapsed_seconds=self.elapsed_seconds)
            # assert 0
            return None

        eligible = UtilsBase.time_stamp_to_datetime(self.eligible) if self.eligible not in [None, "Unknown"] else None
        if eligible:
            return ((s - eligible).total_seconds() / 3600)
        else:
            return None

    @cached_property
    def rgu_days(self): return (self.time_limit / 24) * self.rgus

    @cached_property
    def rgu_multiplier(self):
        # rgu_multiplier = MachineInfo.gpu2info.get(self.gpu_type, dict()).get("rgu_multiplier", 1)
        rgu_multiplier = MachineInfo.gpu2info.get(self.gpu_type, argparse.Namespace(rgus_per_gpu=1)).rgus_per_gpu
        return rgu_multiplier
    
    @cached_property
    def rgus(self): return self.gpus * self.rgu_multiplier

    @cached_property
    def full_node(self): return self.nodes > 1 or (self.mem_raw == 0) or any(["bynode" in p for p in self.partitions])

    @cached_property
    def state_explained(self):
        if self.state in ["pending", "running", "complete"]:
            return self.state
        elif self.state.startswith("cancelled by"):
            return "complete"
        elif self.state == "cancelled" and self.elapsed_seconds == 0:
            return "cancelled_before_start"
        else:
            _ = twrite(f"[WARNING] job {self.jobid} has unexpected state {self.state} and elapsed_seconds {self.elapsed_seconds}. Returning state={self.state}")
            return self.state
    
    @cached_property
    def queue_time_to_time_alloc(self):
        return None if self.queue is None else self.queue / self.time_limit

    @cached_property
    def queue_time_to_time_alloc_normalized_by_rgu(self):
        """Returns the ratio of the queue time to what the runtime would have been if
        the job were converted to using a single RGU of its type.
        """
        if self.queue is None:
            return None

        # Look at ratio of the RGUs requested to the RGUs given by using a single GPU
        # of the cluster's default type. 
        default_gpu_alias = node2config["default"].gpu_alias
        default_rgus_per_gpu = MachineInfo.gpu2info.get(default_gpu_alias, argparse.Namespace(rgus_per_gpu=1)).rgus_per_gpu

        rgu_multiplier = self.rgus / default_rgus_per_gpu
        time_limit_single_gpu = self.time_limit * rgu_multiplier # How long the compute would take to execute on a single GPU
        return self.queue / time_limit_single_gpu

    def __repr__(self):
        return f"JobInfoHistorical(jobid={self.jobid}, user={self.user}, account={self.account}, partition={self.partition}, name={self.name}, state={self.state}, start_time={self.start_time}, end_time={self.end_time}, elapsed_seconds={self.elapsed_seconds}, exit_code={self.exit_code})"


    @staticmethod
    def get_historical_jobs(*, user=os.getlogin(),
        account=UserConfig.cluster2accounts.get(Utils.get_cluster_type(), []),
        start=None, end=None, partition=None,
        verbose=0):
        """Returns a list of JobInfoHistorical objects for the specified filters."""

        user_str = "" if args.user == "all" else f"--user {args.user}"
        account_str = "" if args.account == "all" else f"--account {args.account}"
        start_str = f"--starttime {args.start}" if args.start is not None else ""
        end_str = f"--endtime {args.end}" if args.end is not None else ""

        job_attr2format_str = dict(account="Account",
            elapsed_seconds="ElapsedRaw",
            eligible="Eligible",
            end_time="End",
            exit_code="ExitCode",
            jobid="JobID",
            nodes="NNodes",
            partition="Partition",
            planned="Planned",
            priority="Priority",
            reason="Reason",
            cpus="ReqCPUS",
            mem="ReqMem",
            tres="ReqTres",
            start_time="Start",
            state="State",
            time_limit_minutes="TimeLimitRaw",
            user="User",)

        format_str = ",".join(job_attr2format_str.values())
        cmd = f"sacct -X {user_str} {account_str} {start_str} {end_str} --format=\"{format_str}\" --noheader --parsable2 --delimiter=' | '"

        if verbose:
            twrite(f"[INFO] Running command: {cmd}")
        result = subprocess.getoutput(cmd)

        if verbose:
            twrite(f"[INFO] Command output:\n{result}")

        idx2job_attr = {idx: attr for idx,attr in enumerate(job_attr2format_str.keys())}
        lines = [line.strip().split("|") for line in result.splitlines()]
        twrite(lines[:100])
        job_data = [{idx2job_attr[idx]: line_data for idx, line_data in enumerate(line)} for line in lines]
        job_infos = [JobInfoHistorical(**jd) for jd in job_data]
        return job_infos

def exp_name(args):
    cluster = Utils.get_cluster_type()
    cur_time = formatted_full = now.strftime("%Y_%m_%d_%H_%M_%S")
    year, month, day, hour, minute, second = cur_time.split("_")
    time_into_day = hour * 3600 + minute * 60 + second
    time_str = f"{year}_{month}_{day}_{time_into_day}"
    return f"job_history-{cluster}-User{','.join(args.user)}-Account{','.join(args.account)}-Start{args.start}-End{args.end}-Partition{args.partition}-{time_str}"

def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--start", type=str, default="1970-01-01",
        help="Start date (inclusive) in YYYY-MM-DD format")
    P.add_argument("--end", type=str, default=None,
        help="End date (inclusive) in YYYY-MM-DD format. Not specifying means up to the present.")
    P.add_argument("--user", type=str, default=[os.getlogin()], nargs="+",
        help="Username(s) to filter by, or 'all' for all users in specified accounts. Default is current user")
    P.add_argument("--account", type=str, nargs="+", default=UserConfig.cluster2accounts.get(Utils.get_cluster_type(), []),
        help="Account(s) to filter by. Default is all accounts available to the users.")

    P.add_argument("--partition", type=str, nargs="+", default=None,
        help="Partition(s) to filter by. Default is all partitions.")

    P.add_argument("--save_dir", type=str, default=UserConfig.slurm_job_data_dir,
        help=f"Directory to save job history data to. Default is {UserConfig.slurm_job_data_dir}.")
    
    P.add_argument("-v", "--verbose", action="count", default=0, help="Increase output verbosity (e.g., -v, -vv, -vvv)")
    args = P.parse_args()

    print(args)

    args.user = "all" if "all" in args.user else ",".join(UtilsBase.flatten(",".join(args.user).split(",")))
    args.account = "all" if "all" in args.account else ",".join(UtilsBase.flatten(",".join(args.account).split(",")))
    args.partition = ",".join(UtilsBase.flatten(",",join(args.partition.split(",")))) if args.partition is not None else None

    if args.user == "all" and args.account == "all":
        raise ValueError("Cannot specify both --user all and --account all, as this would return jobs for all users on the cluster. Please specify at least one user or account to filter by.")

    return args



if __name__ == "__main__":
    args = get_args()
    job_infos = JobInfoHistorical.get_historical_jobs(user=args.user,
        account=args.account,
        start=args.start,
        end=args.end,
        partition=args.partition,
        verbose=args.verbose)

    job_infos_with_queue = [ji for ji in job_infos if ji.queue is not None]
    twrite(f"Found {len(job_infos)} jobs matching filters, of which {len(job_infos_with_queue)} have valid queue time information.")


    job_infos_sorted_by_queue = sorted(job_infos_with_queue, key=lambda ji: ji.queue, reverse=True)
    job_infos_sorted_by_queue_to_alloc_time = sorted(job_infos_with_queue, key=lambda ji: ji.queue_time_to_time_alloc, reverse=True)
    job_infos_sorted_by_queue_to_alloc_time_normalized_by_rgu = sorted(job_infos_with_queue, key=lambda ji: ji.queue_time_to_time_alloc_normalized_by_rgu, reverse=True)

    twrite(f"Top 10 jobs by queue time:")
    for i, ji in enumerate(job_infos_sorted_by_queue[:10]):
        twrite(f"  {i+1}. {ji.jobid}: queue={ji.queue}H gpus={ji.gpus}x{ji.gpu_type} (rgus={ji.rgus}) requested_time={ji.time_limit}H eligible={ji.eligible} start={ji.start_time} end={ji.end_time}")
    
    print("\n")
    twrite(f"Top 10 jobs by queue to alloc time ratio:")
    for i, ji in enumerate(job_infos_sorted_by_queue_to_alloc_time[:10]):
        twrite(f"  {i+1}. {ji.jobid}: queue={ji.queue}H time_limit={ji.time_limit}H ratio={ji.queue_time_to_time_alloc:.2f} gpus={ji.gpus}x{ji.gpu_type} (rgus={ji.rgus}) eligible={ji.eligible} start={ji.start_time} end={ji.end_time}")

    print("\n")
    twrite(f"Top 10 jobs by queue to alloc time ratio normalized by RGUs:")
    for i, ji in enumerate(job_infos_sorted_by_queue_to_alloc_time_normalized_by_rgu[:10]):
        twrite(f"  {i+1}. {ji.jobid}: queue={ji.queue}H time_limit={ji.time_limit}H ratio_normalized_by_rgu={ji.queue_time_to_time_alloc_normalized_by_rgu:.2f} gpus={ji.gpus}x{ji.gpu_type} (rgus={ji.rgus}) eligible={ji.eligible} start={ji.start_time} end={ji.end_time}")
