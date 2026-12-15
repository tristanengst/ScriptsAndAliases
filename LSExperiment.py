"""Python script supporting functionality to list experiment folder contents in a way
similar to the ls command, but without needing to know the full path to the experiment
folder—just an identifying substring will do.

The functionality to find experiment folders comes from FileFinding.py, which in turn
relies on configuration in UserConfig.py.

MOTIVATION AND EXAMPLE USAGE:
Suppose that we have checkpoints stored under ~/scratch/IMLE-SSL/models_imle, and we
know that an experiment we're interested in has 'abc123' as a unique string in its
name, with possibly other parts of the name tacked on at either end.

Now, you could in principle run ls on this experiment folder via:
ls -various_ls_options ~/scratch/IMLE-SSL/models_imle/*abc123*

But obviously this sucks because you have to type the whole path. Try doing this for a
few dozen experiments on a deadline to appreciate just *how much* this sucks.

Solution (if you have the aliases set up):
lse abc123 -various_ls_options

"""

import argparse
import shlex
import subprocess
import sys

import FileFinding
from UtilsBase import twrite

if __name__ == "__main__":
    P = argparse.ArgumentParser(description="List contents of experiment folders matching a given name or glob pattern. Other arguments ls accepts (eg. -lt, --sort=size) go to ls; sizes are human-readable.",
        add_help=False,
        allow_abbrev=False)
    P.add_argument("experiments", type=str, nargs="*", metavar="experiment",
        help="Experiment name, or glob pattern to match multiple experiment folders. Only one level (ie. that containing experiment folders) of the file hierarchy is searched.")
    P.add_argument("--search_dirs", nargs="+", default=FileFinding.exp_search_dirs,
        help="Directories to search for experiments in")
    P.add_argument("--debug", action="store_true", help="If set, print debug info")
    P.add_argument("--help", action="help", help="Show this help message and exit")

    # Valid ls arguments aren't experiments, and ls values are attached (eg.
    # --sort=size), so each ls argument is one string. Of what argparse leaves or
    # takes as experiments (it reads -1 as a number), those starting with '-' that ls
    # accepts go to ls and the rest are experiments (eg. -seed2-abc123-).
    if "--" in sys.argv:
        P.error("lse takes no '--': give ls arguments directly, with values attached (eg. --sort=size)")
    args, unparsed_args = P.parse_known_args()
    candidates = args.experiments + unparsed_args
    ls_args = [a for a in candidates if a.startswith("-") and subprocess.run(f"ls {shlex.quote(a)} -d /", shell=True, capture_output=True).returncode == 0]
    experiments = [a for a in candidates if not a in ls_args]
    if len(experiments) == 0:
        P.error("no experiment given")

    found_experiments = []
    for experiment in experiments:
        # This will return a list of all matches if * is included in [experiment], and
        # will otherwise attempt to resolve to a single experiment folder (string)
        found = FileFinding.str_to_exp_folder(experiment,
            search_dirs=args.search_dirs,
            resolve="all" if "*" in experiment else "half_then_user")
        found_experiments += [found] if isinstance(found, str) else found

    ls_args_str = " ".join(["-h"] + [shlex.quote(a) for a in ls_args])
    ls_experiments_str = " ".join(found_experiments)
    ls_command = f"ls --color=always {ls_args_str} {ls_experiments_str}"
    if args.debug:
        _ = twrite(f"Running command: {ls_command}")
    ls_output = subprocess.run(ls_command, shell=True, capture_output=True).stdout.decode("utf-8")

    # ls heads each folder's listing with its path only when listing several
    if len(found_experiments) == 1:
        _ = print(found_experiments[0])
    _ = print(ls_output)

