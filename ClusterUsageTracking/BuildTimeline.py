"""Builds idealized timelines of an account's jobs: what would have happened if every
job had started as soon as it was submitted, as though nobody outside the account used
the cluster. Timelines are built in memory from the database written by GetJobData.py
and are never saved. They contain no notion of windows or metrics; those are computed
from a timeline separately.

A timeline starts at a given date. Its rules are:
- Jobs that ended (or were cancelled) before the start are dropped.
- Jobs actually running at the start keep their actual start ('fixed').
- Chains (see GetJobData.get_chain_key) run as one continuous job, from their first
    link's submit time (or the start, if later) for the summed runtime of the links that
    ran. A job cancelled before starting and then resubmitted is merged into the chain
    of its resubmission, so the resubmission starts at the original's submit time.
- A link can't start before the idealized end of its -d predecessors (or their
    idealized start, for 'after').
- Elements of an array with throttle N run in task order in N slots.
- Never-run jobs that weren't cancelled (eg. FAILED at launch) are dropped.

Variants differ only in how 'hypothetical' jobs are treated, ie. chains in which no job
ran because all were cancelled before starting:
    full            -- they run for their full time limit
    until_cancel    -- they run until the earlier of their time limit and when they
                        were actually cancelled
    none            -- they don't exist

Usage:
    from BuildTimeline import build_timeline
    timeline = build_timeline(load_jobs(), start, variant="full") # (job_id, attempt) -> IdealJobData

    python BuildTimeline.py --start 2026-06-05T02:00:00          # Prints sanity checks
"""
import argparse
from collections import defaultdict
import dataclasses
from dataclasses import dataclass, fields
import datetime
import heapq
import sys

from GetJobData import JobData, load_jobs, get_chain_key, DEFAULT_DB
from UtilsBase import twrite

VARIANTS = ["full", "until_cancel", "none"]
DEFAULT_START = "2026-06-05T02:00:00" # Jobs ending earlier have been purged from sacct
RESUBMIT_WINDOW = datetime.timedelta(hours=48)

sys.setrecursionlimit(20000) # Resolving dependencies recurses along -d links


@dataclass(repr=False)
class IdealJobData(JobData):
    """A JobData in an idealized timeline. Its start_time, end_time, eligible_time and
    run_hours are idealized and its queue times are zero. [actual] is the JobData as it
    actually happened.
    """
    chain_key: tuple = None
    hypothetical: bool = False  # Never actually ran, since it was cancelled before starting
    fixed: bool = False         # Was actually running at the timeline's start, so keeps its start
    actual: JobData = None

def job_key(job): return (job.job_id, job.attempt)


######################################################################################
# Preparing jobs
######################################################################################
def parse_array_tasks(job_id):
    """Returns the task IDs in an array record like '123_[1-3,7,10-20:5%2]'."""
    spec = job_id.partition("_")[2].strip("[]").split("%")[0]
    tasks = []
    for part in spec.split(","):
        task_range, _, step = part.partition(":")
        first, _, last = task_range.partition("-")
        tasks += range(int(first), int(last or first) + 1, int(step or 1))
    return tasks

def expand_array_records(jobs):
    """Returns [jobs] with each record like '123_[5-8%1]', which groups array elements
    cancelled before starting, split into one JobData per element.
    """
    result = []
    for j in jobs:
        if j.array_job_id is not None and j.array_task_id is None:
            result += [dataclasses.replace(j, job_id=f"{j.array_job_id}_{t}", array_task_id=t)
                for t in parse_array_tasks(j.job_id)]
        else:
            result.append(j)
    return result

def match_resubmissions(jobs):
    """Returns a dict mapping the key of each job cancelled before starting to the key of
    its resubmission: the earliest not-yet-matched job by the same user with an identical
    submit line, submitted within RESUBMIT_WINDOW after the cancellation.
    """
    line2jobs = defaultdict(list)
    for j in jobs:
        line2jobs[(j.user, j.submit_line)].append(j)

    resubmissions = {}
    for group in line2jobs.values():
        group.sort(key=lambda j: j.submit_time)
        matched = set()
        for i,j in enumerate(group):
            if j.ran or j.state != "CANCELLED" or j.end_time is None:
                continue
            for k in group[i+1:]:
                if k.submit_time > j.end_time + RESUBMIT_WINDOW:
                    break
                elif k.submit_time >= j.end_time and job_key(k) not in matched:
                    resubmissions[job_key(j)] = job_key(k)
                    matched.add(job_key(k))
                    break
    return resubmissions

def build_chains(jobs, resubmissions):
    """Returns a dict mapping chain keys to lists of JobData, where chains are those of
    GetJobData.get_chain_key, with cancelled jobs merged into their resubmission's chain.
    """
    parent = dict()
    def find(k):
        while parent.get(k, k) != k:
            k = parent[k]
        return k

    key2job = {job_key(j): j for j in jobs}
    for original, resubmission in resubmissions.items():
        a, b = find(get_chain_key(key2job[original])), find(get_chain_key(key2job[resubmission]))
        if a != b:
            parent[a] = b

    chains = defaultdict(list)
    for j in jobs:
        chains[find(get_chain_key(j))].append(j)
    return chains


######################################################################################
# Scheduling
######################################################################################
class TimelineBuilder:
    """Schedules chains of jobs into an idealized timeline. A 'unit' is scheduled at
    once: either a chain, or all single-job chains of one throttled array.
    """
    def __init__(self, chains, start, variant):
        self.start, self.variant = start, variant
        self.chains = chains
        self.timeline = dict()          # job key -> IdealJobData
        self.done, self.in_progress = set(), set()
        self.num_cycles = 0
        self.unknown_dependencies = set()

        self.link2chain = {job_key(j): k for k,chain in chains.items() for j in chain}
        self.chain2unit = dict()
        self.unit2chains = defaultdict(list)
        for k,chain in chains.items():
            j = chain[0]
            is_throttled_element = (len(chain) == 1 and j.array_throttle is not None
                and j.array_task_id is not None and k[0] == "job")
            self.chain2unit[k] = ("array", j.user, j.array_job_id) if is_throttled_element else ("chain", k)
            self.unit2chains[self.chain2unit[k]].append(k)

        self.array2links, self.job_id2links, self.raw2links = defaultdict(list), defaultdict(list), defaultdict(list)
        for chain in chains.values():
            for j in chain:
                if j.array_job_id is not None:
                    self.array2links[j.array_job_id].append(j)
                self.job_id2links[j.job_id].append(j)
                self.raw2links[j.job_id_raw].append(j)

    def build(self):
        for unit in self.unit2chains:
            self.resolve(unit)
        return self.timeline

    def resolve(self, unit):
        """Schedules [unit] if it hasn't been already, after scheduling its predecessors."""
        if unit in self.done:
            return
        elif unit in self.in_progress:
            self.num_cycles += 1
            return
        self.in_progress.add(unit)

        if unit[0] == "array":
            chain_keys = sorted(self.unit2chains[unit], key=lambda k: self.chains[k][0].array_task_id)
            slots = [datetime.datetime.min] * self.chains[chain_keys[0]][0].array_throttle
            for k in chain_keys:
                end = self.schedule_chain(k, not_before=heapq.heappop(slots))
                heapq.heappush(slots, end)
        else:
            self.schedule_chain(unit[1])

        self.in_progress.remove(unit)
        self.done.add(unit)

    def lookup(self, dep_id):
        """Returns the JobData a dependency on [dep_id] refers to."""
        if dep_id in self.array2links:
            return self.array2links[dep_id] # A dependency on an array is on all its elements
        links = self.job_id2links.get(dep_id) or self.raw2links.get(dep_id)
        if links is None:
            self.unknown_dependencies.add(dep_id)
        return links or []

    def dependency_constraint(self, link, chain_key):
        """Returns the earliest time [link] can start given its -d dependencies."""
        t = datetime.datetime.min
        for dep_type, dep_id in link.dependencies:
            if dep_type == "singleton" or dep_id is None:
                continue # Singleton jobs are already merged into chains
            predecessors = self.lookup(dep_id)
            if dep_type == "aftercorr":
                predecessors = [p for p in predecessors if p.array_task_id == link.array_task_id]
            for p in predecessors:
                p_chain_key = self.link2chain[job_key(p)]
                if p_chain_key == chain_key:
                    continue
                self.resolve(self.chain2unit[p_chain_key])
                if (ideal := self.timeline.get(job_key(p))) is not None:
                    t = max(t, ideal.start_time if dep_type == "after" else ideal.end_time)
        return t

    def schedule_chain(self, chain_key, not_before=datetime.datetime.min):
        """Schedules chain [chain_key] to start no earlier than [not_before], and returns
        when it ends.
        """
        chain = self.chains[chain_key]
        ran = sorted([j for j in chain if j.ran], key=lambda j: j.start_time)
        hypothetical = len(ran) == 0
        links = sorted(chain, key=lambda j: (j.submit_time, j.attempt)) if hypothetical else ran

        fixed = not hypothetical and ran[0].start_time <= self.start
        t = ran[0].start_time if fixed else max(min(j.submit_time for j in chain), self.start, not_before)
        for idx,link in enumerate(links):
            if not (fixed and idx == 0):
                t = max(t, self.dependency_constraint(link, chain_key))
            if hypothetical:
                end = t + datetime.timedelta(hours=link.time_limit_hours or 0)
                end = min(end, link.end_time) if self.variant == "until_cancel" else end
                if end <= t:
                    continue
            else:
                end = t + datetime.timedelta(hours=link.run_hours)
            self.timeline[job_key(link)] = make_ideal(link, t, end, chain_key, hypothetical, fixed and idx == 0)
            t = end
        return t

def make_ideal(link, start, end, chain_key, hypothetical, fixed):
    values = {f.name: getattr(link, f.name) for f in fields(JobData)} | dict(
        eligible_time=start, start_time=start, end_time=end, ran=True,
        run_hours=(end - start).total_seconds() / 3600,
        queue_hours=0.0, queue_hours_started=0.0, queue_hours_cancelled=None)
    return IdealJobData(**values, chain_key=chain_key, hypothetical=hypothetical, fixed=fixed, actual=link)


######################################################################################
# Building timelines
######################################################################################
def prepare_chains(jobs, start, variant):
    """Returns (chains, dropped) where [chains] maps chain keys to the JobData in [jobs]
    relevant to a timeline starting at [start] under [variant], and [dropped] maps a
    reason to the JobData dropped for it.
    """
    dropped = defaultdict(list)
    kept = []
    for j in expand_array_records(jobs):
        if (j.end_time or j.submit_time) <= start:
            dropped["ended_before_start"].append(j)
        elif not j.ran and j.state != "CANCELLED":
            dropped["never_ran_not_cancelled"].append(j)
        else:
            kept.append(j)

    chains = build_chains(kept, match_resubmissions(kept))
    if variant == "none":
        for k in [k for k,chain in chains.items() if not any(j.ran for j in chain)]:
            dropped["hypothetical"] += chains.pop(k)
    return chains, dropped

def build_timeline(jobs, start, variant="full", return_builder=False):
    """Returns a dict mapping (job_id, attempt) to IdealJobData for the idealized timeline
    of JobData [jobs] starting at datetime [start] under [variant] (see VARIANTS).
    """
    assert variant in VARIANTS, f"variant must be one of {VARIANTS}, not {variant}"
    chains, dropped = prepare_chains(list(jobs), start, variant)
    builder = TimelineBuilder(chains, start, variant)
    timeline = builder.build()
    return (timeline, builder, dropped) if return_builder else timeline


######################################################################################
# Sanity checks. These test that timelines follow their rules; they compute no metrics.
######################################################################################
def check_timeline(timeline, builder, dropped, start):
    real = [j for j in timeline.values() if not j.hypothetical]
    hypothetical = [j for j in timeline.values() if j.hypothetical]
    twrite(f"  scheduled: {len(real)} real + {len(hypothetical)} hypothetical | dropped: { {k: len(v) for k,v in dropped.items()} }")

    # Every job that actually ran and ended after the start must appear exactly once
    should_appear = {job_key(j) for chain in builder.chains.values() for j in chain if j.ran}
    missing = should_appear - {job_key(j) for j in real}
    twrite(f"  jobs that ran but are missing from the timeline: {len(missing)}")

    # Contributed time is the same as actual runtime for real jobs
    bad_runtime = [j for j in real if abs(j.run_hours - j.actual.run_hours) > 1e-6]
    twrite(f"  real jobs whose runtime changed: {len(bad_runtime)}")

    # Idealized starts should be no earlier than the timeline start, unless fixed
    early = [j for j in timeline.values() if not j.fixed and j.start_time < start]
    twrite(f"  non-fixed jobs starting before the timeline start: {len(early)}")

    # Idealizing should only make real jobs start earlier
    later = sorted([j for j in real if j.start_time > j.actual.start_time + datetime.timedelta(seconds=1)],
        key=lambda j: j.start_time - j.actual.start_time, reverse=True)
    twrite(f"  real jobs starting LATER than they actually did: {len(later)}")
    for j in later[:5]:
        twrite(f"    {j.job_id}:{j.attempt} {j.chain_key[0]} chain, ideal {j.start_time} vs actual {j.actual.start_time}")

    # Links of a chain must not overlap
    chain2jobs = defaultdict(list)
    for j in timeline.values():
        chain2jobs[j.chain_key].append(j)
    overlaps = sum(a.end_time > b.start_time + datetime.timedelta(seconds=1)
        for v in chain2jobs.values() for a,b in zip(sorted(v, key=lambda j: j.start_time), sorted(v, key=lambda j: j.start_time)[1:]))
    twrite(f"  overlapping links within chains: {overlaps}")
    twrite(f"  dependency cycles: {builder.num_cycles} | dependencies on jobs not in the data: {len(builder.unknown_dependencies)}")

def get_args():
    P = argparse.ArgumentParser()
    P.add_argument("--start", type=str, default=DEFAULT_START,
        help=f"Start of the timeline in ISO format. Default is {DEFAULT_START}")
    P.add_argument("--db", type=str, default=DEFAULT_DB,
        help=f"JSON database written by GetJobData.py. Default is {DEFAULT_DB}")
    return P.parse_args()

if __name__ == "__main__":
    args = get_args()
    start = datetime.datetime.fromisoformat(args.start)
    jobs = load_jobs(args.db).values()
    variant2timeline = dict()
    for variant in VARIANTS:
        timeline, builder, dropped = build_timeline(jobs, start, variant=variant, return_builder=True)
        variant2timeline[variant] = timeline
        twrite(f"Variant {variant}:")
        check_timeline(timeline, builder, dropped, start)

    # Hypothetical jobs can delay real ones through dependencies and array throttles, so
    # real jobs may differ between variants
    for variant in VARIANTS[1:]:
        differ = sum(variant2timeline[variant][k].start_time != j.start_time
            for k,j in variant2timeline[VARIANTS[0]].items() if not j.hypothetical)
        twrite(f"Real jobs whose start differs between {VARIANTS[0]} and {variant}: {differ}")
