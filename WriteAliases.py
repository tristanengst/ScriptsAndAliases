"""Writes useful ML aliases to .zshrc and .bashrc files, and links the Claude Code skills in
Private/ClaudeSkills into ~/.claude/skills, where Claude Code finds them from any folder."""

import argparse
import os
import os.path as osp
import re

import Utils

start_str = """
# .bashrc

# Source global definitions
if [ -f /etc/bashrc ]; then
. /etc/bashrc
fi

# Uncomment the following line if you don't like systemctl's auto-paging feature:
# export SYSTEMD_PAGER=

# USEFUL
# "salloc --time=1:0:0 --ntasks=1 --account=rrg-keli --mem=100G --nodes=1 --cpus-per-task=12 --gres=gpu:h100:1"

# LOAD PYTHON
source ~/py311IMLESSL/bin/activate
"""

aliases = [
    "# START USEFUL ML ALIASES",

    # Nicer to not have to type all of this
    "alias dfb=\"diskusage_report --per_user --all_users \"",

    # Useful on SLURM, doesn't require a Python script
    "alias sqbf=\"squeue -u $USER -O 'JobArrayID:.10,Name:.175,State:.8,TimeLeft:.10'\"",
    "alias historyb=\"history | cut -c 8-\"",
    "alias sshareb=\"sshare -l -A rrg-keli_gpu; sshare -l -A def-keli_gpu\"",
    "alias scn=\"scontrol show nodes\"",

    ##################################################################################
    # Useful on SLURM, requires a Python script
    ##################################################################################
    "alias makedef=\"python ~/.ScriptsAndAliases/SwitchAccounts.py --account def --job\"",
    "alias makerrg=\"python ~/.ScriptsAndAliases/SwitchAccounts.py --account rrg --job\"",
    "alias scb=\"python ~/.ScriptsAndAliases/Scb.py --job \"",
    "alias scu=\"python ~/.ScriptsAndAliases/Scu.py \"",
    "alias extract_job_ids=\"python ~/.ScriptsAndAliases/ExtractJobIds.py \"",
    "alias extract_jobids=\"python ~/.ScriptsAndAliases/ExtractJobIds.py \"",
    "alias exj=\"python ~/.ScriptsAndAliases/ExtractJobIds.py \"",

    # LS a model without typing an annoying path
    "alias lse=\"python ~/.ScriptsAndAliases/LSExperiment.py \"",

    # cd into a model folder without typing an annoying path. A function, since cd
    # must run in this shell (CDExperiment.py)
    """cde() {
    local exp_folder
    exp_folder=$(python ~/.ScriptsAndAliases/CDExperiment.py "$@") && cd "$exp_folder"
    }""",
    "[ -n \"$BASH_VERSION\" ] && complete -C \"python ~/.ScriptsAndAliases/CDExperiment.py --complete\" cde",

    # Common ways to run Sqb2.py.
    "alias sqb=\"python ~/.ScriptsAndAliases/Sqb2.py \"",
    "alias lm_job_monitor=\"python3 ~/.ScriptsAndAliases/lm_job_monitor.py \"",       
    "alias sqba=\"python ~/.ScriptsAndAliases/Sqb2.py -a \"",
    "alias sqbls=\"python ~/.ScriptsAndAliases/Sqb2.py -ls \"",
    "alias sqbas=\"python ~/.ScriptsAndAliases/Sqb2.py -as \"",
    "alias sqbsa=\"python ~/.ScriptsAndAliases/Sqb2.py -ns \"",
    "alias sqbau=\"python ~/.ScriptsAndAliases/Sqb2.py -au \"",
    "alias sqbasu=\"python ~/.ScriptsAndAliases/Sqb2.py -asu \"",
    "alias sqbaus=\"python ~/.ScriptsAndAliases/Sqb2.py -aus \"",
    "alias sqbl=\"python ~/.ScriptsAndAliases/Sqb2.py -l \"",
    "alias ffg=\"python ~/.ScriptsAndAliases/FindFreeGPUs.py \"",
    "alias ffgc=\"python ~/.ScriptsAndAliases/FindFreeGPUs.py --current \"",

    # Quiet output, saves cluster state to a file
    "alias sqbr=\"python ~/.ScriptsAndAliases/Sqb2.py -ausq --record default --verbose 0\"", 

    "alias scancelb=\"python ~/.ScriptsAndAliases/Scancelb.py \"",
    "alias extract_uids=\"python ~/.ScriptsAndAliases/ExtractUIDs.py --jobs \"",
    "alias exu=\"python ~/.ScriptsAndAliases/ExtractUIDs.py --jobs \"",
    "alias exclude_nodes=\"python ~/.ScriptsAndAliases/ModifyNodeExclusion.py -n\"",
    "alias include_nodes=\"python ~/.ScriptsAndAliases/ModifyNodeExclusion.py +n\"",
    "alias modify_node_exclusion=\"python ~/.ScriptsAndAliases/ModifyNodeExclusion.py \"",
    "alias check_duplicate_jobs=\"python ~/.ScriptsAndAliases/CheckDuplicateJobs.py\"",

    # Prints a job's output and/or SLURM script given a substring from its name
    "alias jcat=\"python ~/.ScriptsAndAliases/JobCat.py -r --substr \"",
    "alias jcats=\"python ~/.ScriptsAndAliases/JobCat.py -s --substr \"",
    "alias jcate=\"python ~/.ScriptsAndAliases/JobCat.py -e --substr \"",

    # Prints a job's command given a substring from its name
    "alias scmd=\"python ~/.ScriptsAndAliases/ShowCommand.py --substrs \"",

    # Allocates a node
    "alias sallocb=\"python ~/.ScriptsAndAliases/GetInteractiveJob.py salloc \"",
    "alias srunb=\"python ~/.ScriptsAndAliases/GetInteractiveJob.py srun \"",

    # Updates ScriptsAndAliases
    "alias update_scripts_and_aliases=\"cd ~/.ScriptsAndAliases ; python WriteAliases.py ; cd ~ ; source ~/.bashrc\"",

    # Updates SLURM scripts' sbatch arguments
    "alias sbu=\"python ~/.ScriptsAndAliases/UpdateSlurmScript.py \"",
    
    ##################################################################################
    # Useful APEX workstations and servers: DDP and TaskSet
    ##################################################################################
    "alias python_ddp=\"python ~/.ScriptsAndAliases/TorchRun.py --no-taskset \"",
    "alias tpython_ddp=\"python ~/.ScriptsAndAliases/TorchRun.py --taskset \"",
    
    # Try deprecating these, since the complexity involved became huge.
    # "alias python_ddp1=\"torchrun --standalone --nnodes=1 --nproc-per-node 1\"",
    # "alias python_ddp2=\"torchrun --standalone --nnodes=1 --nproc-per-node 2\"",
    # "alias python_ddp3=\"torchrun --standalone --nnodes=1 --nproc-per-node 3\"",
    # "alias python_ddp4=\"torchrun --standalone --nnodes=1 --nproc-per-node 4\"",
    # "alias python_ddp5=\"torchrun --standalone --nnodes=1 --nproc-per-node 5\"",
    # "alias python_ddp6=\"torchrun --standalone --nnodes=1 --nproc-per-node 6\"",
    # "alias python_ddp7=\"torchrun --standalone --nnodes=1 --nproc-per-node 7\"",
    # "alias python_ddp8=\"torchrun --standalone --nnodes=1 --nproc-per-node 8\"",
    # "alias python_ddp9=\"torchrun --standalone --nnodes=1 --nproc-per-node 9\"",
    # "alias python_ddp10=\"torchrun --standalone --nnodes=1 --nproc-per-node 10\"",

    

    
    # "alias tpython_ddp1=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp1\"",
    # "alias tpython_ddp2=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp2\"",
    # "alias tpython_ddp3=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp3\"",
    # "alias tpython_ddp4=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp4\"",
    # "alias tpython_ddp5=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp5\"",
    # "alias tpython_ddp6=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp6\"",
    # "alias tpython_ddp7=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp7\"",
    # "alias tpython_ddp8=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp8\"",
    # "alias tpython_ddp9=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp9\"",
    # "alias tpython_ddp10=\"python ~/.ScriptsAndAliases/TaskSet.py python_ddp10\"",

    # "alias tpythonb=\"python ~/.ScriptsAndAliases/TaskSet.py --basic python \"",
    # "alias tpython=\"python ~/.ScriptsAndAliases/TaskSetBasic.py \"",
    # "alias tpython0=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 0 \"",
    # "alias tpython1=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 1 \"",
    # "alias tpython2=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 2 \"",
    # "alias tpython3=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 3 \"",
    # "alias tpython4=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 4 \"",
    # "alias tpython5=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 5 \"",
    # "alias tpython6=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 6 \"",
    # "alias tpython7=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 7 \"",
    # "alias tpython8=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 8 \"",
    # "alias tpython9=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 9 \"",
    # "alias tpython10=\"python ~/.ScriptsAndAliases/TaskSetBasic.py --strip_gpus 10 \""
    ##################################################################################
    ##################################################################################
    ##################################################################################

    # Workstation SLURM wherever it's built (SLURM/Setup.md), even where another SLURM's client is
    # installed too (A3, V21), as the workstation SLURM is the one used there
    "[ -x ~/.local/slurm/bin/sbatch ] && . ~/.ScriptsAndAliases/SLURM/env.sh",

    # Useful on APEX workstations and servers: Miscellanous
    "alias get_wandb_id=\"python -c 'import uuid ; print(str(uuid.uuid4())[:8])'\"",
    "alias find_free_gpus=\"python ~/.ScriptsAndAliases/FindFreeGPUs.py --hosts \"",
    "alias killwandb=\"pkill -u $USER -9 wandb\"",
    "alias rsyncb=\"python ~/.ScriptsAndAliases/Rsyncb.py \"",
    "alias rsyncbf=\"python ~/.ScriptsAndAliases/Rsyncb.py --filter_checkpoints \"",
    "alias fsyncb=\"python ~/.ScriptsAndAliases/Rsyncb.py --filter_checkpoints \"",
    "alias send=\"python ~/.ScriptsAndAliases/Rsyncb.py \"",
    "alias getfrom=\"python ~/.ScriptsAndAliases/Rsyncb.py \"",
    "alias claudesend=\"python ~/.ScriptsAndAliases/ClaudeTransfer.py \"",
    "alias sshmfa=\"python ~/.ScriptsAndAliases/SSHCommunication.py --mfa_login \"",

    "alias check_results=\"python ~/.ScriptsAndAliases/CheckResults.py --files \"",
    "alias update_code=\"python ~/.ScriptsAndAliases/UpdateCode.py --substrs \"",
    
    # Sadly, not an alias.
    """pythonact() {
    output=$(python ~/.ScriptsAndAliases/PythonEnvSwitch.py $@)
    echo "$output" | grep -v '^EVAL'
    cmd=$(echo "$output" | grep '^EVAL' | sed 's/^EVAL//')
    eval "$cmd"
    }""",

    # icat: images inline in iTerm2, in or out of tmux and over SSH, with tab completion (ImageCat.py)
    "alias icat=\"python ~/.ScriptsAndAliases/ImageCat.py \"",
    "[ -n \"$BASH_VERSION\" ] && complete -o filenames -o default -C \"python ~/.ScriptsAndAliases/ImageCat.py --complete\" icat",

    "# END USEFUL ML ALIASES"]


# APEX cluster only: manual GPU blockers (SLURM/README.md, "Blocking GPUs by hand") and node
# state changes (SLURM/README.md, "Draining machines"), next to the workstation SLURM line
if Utils.is_apex_cluster():
    insert_idx = aliases.index(next(a for a in aliases if "SLURM/env.sh" in a)) + 1
    aliases[insert_idx:insert_idx] = [
        "alias block_gpus=\"python3 ~/.ScriptsAndAliases/SLURM/BlockGPUsManually.py \"",
        "alias scnu=\"python3 ~/.ScriptsAndAliases/Scnu.py \""]

def alias_to_name(alias): return alias.split("=")[0].strip()

def write_aliases_to_file(fname):
    """Writes the aliases to file [fname], removing any that are already there."""
    aliases_names = set([alias_to_name(a) for a in aliases])
    with open(fname, "r") as f:
        existing_lines = f.readlines()

    # Aliases are only edited between the START and END comments if they exist;
    # otherwise they are added to the end
    if any(l.startswith("# START USEFUL ML ALIASES") for l in existing_lines) and any(l.startswith("# END USEFUL ML ALIASES") for l in existing_lines):
        start_idx = existing_lines.index("# START USEFUL ML ALIASES\n")
        end_idx = existing_lines.index("# END USEFUL ML ALIASES\n")
        lines_before = existing_lines[:start_idx]
        lines_after = existing_lines[end_idx+1:]
    else:
        lines_before = existing_lines
        lines_after = []

    new_lines = lines_before + ["\n"] + aliases + ["\n"] + lines_after
    new_lines = [l.strip() if not l == "\n" else l for l in new_lines]
    new_lines_str = "\n".join(new_lines)

    # Allow at most two newlines in a row
    new_lines_str = re.sub(r"\n{3,}", "\n\n", new_lines_str)

    with open(fname, "w") as f:
        f.write(new_lines_str)

def link_claude_skills(*, skills_src, skills_dst):
    """Symlinks each skill folder in [skills_src] into [skills_dst]. An existing link to the
    wrong place is replaced; a real file or folder there is left alone with a warning, since it
    may be someone's own skill.
    """
    if not osp.isdir(skills_src):
        print(f"No Claude skills at {skills_src} (is the Private submodule checked out?); skipping")
        return
    os.makedirs(skills_dst, exist_ok=True)
    for name in sorted(os.listdir(skills_src)):
        src = osp.join(skills_src, name)
        dst = osp.join(skills_dst, name)
        if not osp.isfile(osp.join(src, "SKILL.md")):
            continue
        if osp.islink(dst):
            if os.readlink(dst) == src:
                continue
            os.remove(dst)
        elif osp.exists(dst):
            print(f"[WARNING] {dst} exists and isn't a link; not linking Claude skill {name}")
            continue
        os.symlink(src, dst)
        print(f"Linked Claude skill {dst} -> {src}")

if __name__ == "__main__":
    P = argparse.ArgumentParser()
    P.add_argument("--files", nargs="+", default=["~/.bashrc", "~/.zshrc"],
        help="Files to write aliases to")
    P.add_argument("--claude_skills_src", default=osp.join(osp.dirname(osp.realpath(__file__)), "Private", "ClaudeSkills"),
        help="Folder of Claude Code skills to link")
    P.add_argument("--claude_skills_dst", default="~/.claude/skills",
        help="Folder Claude Code reads user-level skills from")
    args = P.parse_args()

    args.files = [osp.expanduser(f) for f in args.files]
    for fname in args.files:
        if not osp.exists(fname):
            print(f"File {fname} doesn't exist. Create it and run this script again if you really want it.")
            continue
        _ = write_aliases_to_file(fname)
        print(f"Aliases written to {fname}")

    link_claude_skills(skills_src=args.claude_skills_src, skills_dst=osp.expanduser(args.claude_skills_dst))
