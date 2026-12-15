"""Prints the experiment folder matching an identifying substring, resolving it as lse
(LSExperiment.py) does, but among folders only: if several match, the user is prompted
to choose. If none match, it raises an error.

It backs the shell function cde in WriteAliases.py, which cd's into the printed
folder, since a Python process can't change its parent shell's directory:
cde abc123

Prompts go to stderr, so that stdout carries only the folder. With --complete it
prints bash tab completions for `complete -C`: names of experiment folders matching
the word.
"""

import argparse
import contextlib
import os.path as osp
import sys

import FileFinding

def str_to_exp_folders(s):
    """Returns the experiment folders whose names match [s]. Experiment search dirs
    also hold files (eg. a job's .sh script), which cd can't enter.
    """
    return [m for m in FileFinding.str_to_all_files(s, file_type="exp") if osp.isdir(m)]

if __name__ == "__main__":
    P = argparse.ArgumentParser(description="Print the experiment folder matching a substring",
        add_help=False,
        allow_abbrev=False)
    P.add_argument("experiment", type=str, nargs="?",
        help="Identifying substring of the experiment folder's name")
    P.add_argument("--complete", nargs=argparse.REMAINDER, metavar="COMMAND WORD PREVIOUS_WORD",
        help="Print completions of WORD, one per line; for bash's `complete -C`, which passes these three")
    P.add_argument("--help", action="help", help="Show this help message and exit")

    # argparse leaves an experiment starting with '-' (eg. -seed2-abc123-) unparsed
    args, unparsed_args = P.parse_known_args()
    experiments = ([args.experiment] if args.experiment else []) + unparsed_args

    if args.complete:
        word = args.complete[1]
        completions = sorted({osp.basename(f) for f in str_to_exp_folders(word)}) if word else []

        # bash replaces [word] with the completions' longest common prefix, which can lose
        # [word] when it's mid-name; [word] among them keeps that prefix within [word]
        if len(completions) > 1 and not all(c.startswith(word) for c in completions):
            completions = [word] + completions
        _ = print("\n".join(completions))
    elif not len(experiments) == 1:
        P.error(f"give exactly one experiment, not {experiments}")
    else:
        with contextlib.redirect_stdout(sys.stderr):
            exp_folder = FileFinding.maybe_resolve_multiple_matches(
                matches=str_to_exp_folders(experiments[0]),
                s=experiments[0],
                resolve="half_then_user")
        _ = print(exp_folder)
