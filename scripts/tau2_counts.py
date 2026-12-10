"""Count what τ²-bench result files hold: passes, how conversations ended, tools not there.

`scripts/run_tau2.py` runs the benchmark with this project's client, and the benchmark
writes one `results.json` for each run. This reads those files, with no model and
without the benchmark installed, and counts for each file and for all of them together:

    uv run python scripts/tau2_counts.py /path/to/tau2-bench/data/simulations/RUN-TEST /path/to/tau2-bench/data/simulations/RUN-TRAIN --out data/runs/tau2-counts.json

Each argument is a run's folder, or its `results.json`.

- Tasks and passes. A task passed where the benchmark's reward for its conversation is
  1. The reward is the benchmark's own and is not worked out again. A conversation the
  benchmark gave no reward, such as one it filed as an infrastructure error, is neither
  a pass nor a fail: it is counted under `not_scored`, and a pass is counted out of the
  conversations that were scored.

- How each conversation ended. The benchmark records a reason: the customer stopped,
  the agent stopped, too many tool errors, or the step limit. `run_tau2.py` ends a
  conversation whose prompt no longer fits the context and marks the message
  `context_overflow`; the benchmark files that under the side that stopped. So a
  conversation whose last message carries the mark is counted as ended on a full
  context, the agent's or the customer's, and every other one under the benchmark's
  reason. The benchmark's reasons are given unchanged beside that. Only a side that is
  called through the client can be marked, and `a_full_context_is_marked_for` names the
  sides that are.

- What the task expects. A task is counted as expecting a hand-over to a person where
  its evaluation criteria list the action `transfer_to_human_agents` for the agent.
  Every other task is counted as expecting none. What each group is scored on, by the
  benchmark's own `reward_basis`, is given with it: in the telecom tasks a task with no
  hand-over is scored on the state the customer's phone and line are left in, which is
  to say the fault has to be fixed. Passes and endings are given for each group.

- Calls to tools the agent does not have. The client marks each call the model makes
  that names no tool it was given (`unknown_tool` in the message's raw data), and
  passes it to the benchmark, which answers "Tool ... not found". Counted: such calls,
  the tasks with at least one, the tools named, and beside them every call the agent
  made and the benchmark's "not found" answers to the agent, which is a second count
  of the same thing from the benchmark's side. The same is counted for the simulated
  customer, which is played by a model too. These counts are over every conversation in
  a file, scored or not.

A side is called through the client where the file names one of the run script's own
implementations for it: `ollama_client` for the agent, `ollama_client_gt` for an agent
that is told the steps that solve the task, and `ollama_client_user` for the customer.
A side run another way carries none of the client's marks. For that side the calls to
tools it lacks are not counted, and the output says so in their place and gives only
the calls it made and the benchmark's "not found" answers; a full context of that side
is in no count of endings. The first note says how each side was called, and names an
agent that was told the steps.

A file has to hold one conversation for each task: this counts one trial. Files counted
together have to be made with the same benchmark commit, models and settings, and may
not share a task.

The counts are not a score to set beside published ones. The output says what the
files were made with, and its first note says why. The note ends with which tasks the
files hold: a results file names the benchmark's commit and no version, so the version
and the size of each split of the base set are kept here for the commits this project
has run the benchmark at (`BENCHMARK`), and `benchmark` in the output gives them with
the tasks counted in each split. For a commit that is not listed the note says so and
names no version.

`not_recorded` lists what a label for these counts needs and no results file holds: the
commit of this project's code, the model's quantisation, the thinking and temperature
settings where the run was given none, the seed the model was called with, the settings
of the server the requests went to, a hash of the system prompt and the tools as sent,
and the versions of the benchmark's own environment. Until a run keeps a record of its
own, they come from the command the run was started with. A file does hold the run's
seed and a seed with each conversation, and `conversation_seeds` counts those for each
file, so that the seed in `made_with` is not read as the one every request carried.

The output is not written over an earlier one, and with `--out` this code has to be at
a commit with nothing changed, so the counts can be worked out again.
"""

import argparse
import json
import platform
import re
from collections import Counter
from pathlib import Path

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash
from chihozhwagroup.tools import CallStatus

TRANSFER = "transfer_to_human_agents"
HAND_OVER, NO_HAND_OVER = "a_hand_over_to_a_person", "no_hand_over"
# The benchmark's answer to a call that names a tool it does not have.
NOT_FOUND = re.compile(r"Error: Tool '.+' not found\.")
# The benchmark's names for the two sides, and the names used here.
SIDES = {"assistant": "agent", "user": "customer"}
SPOKEN = {"agent": "agent", "customer": "simulated customer"}
# The names `scripts/run_tau2.py` gives the sides it calls through this project's
# client. Only the client marks a call to a tool a side lacks, and a full context.
TOLD_THE_STEPS = "ollama_client_gt"
THROUGH_THE_CLIENT = {
    "agent": ("ollama_client", TOLD_THE_STEPS),
    "customer": ("ollama_client_user",),
}
# What another caller puts before a model's name to say who serves it. The run script
# takes these off, so a name with one and the name without are one model.
PROVIDERS = ("ollama_chat/", "ollama/")
NOT_MARKED = (
    "Not counted: this side was not called through this project's client, which is what "
    "marks such a call."
)
# The benchmark at the commits this project has run it at. A results file names the
# commit and no version: the version is from `pyproject.toml` in the benchmark's
# checkout at that commit, and the number of tasks in each split of a domain's base set
# from its `split_tasks.json`, where the train and test splits share no task and are
# together the base set.
BENCHMARK = {
    "eb922f20204e3ed2e639699c87c6844f294d48e2": {
        "version": "2.0.0",
        "base_set": {"telecom": {"train": 74, "test": 40}},
        "against_earlier_versions": (
            "By the benchmark's own change log, a run of version 2.0 is not "
            "input-identical to one of an earlier version: tasks were replaced under the "
            "ids they had and the simulated customer's prompt was changed. So a count "
            "here is not set beside a score from an earlier version either."
        ),
    },
}
SERVER = (
    "The settings of the Ollama server the requests went to: how many it serves at once "
    "(its slots, `OLLAMA_NUM_PARALLEL`) and whether its slots keep one prompt cache "
    "between them (`OLLAMA_MULTIUSER_CACHE`). `run_tau2.py` is run against a second server started "
    "for the benchmark with settings of its own, and the options the run was given hold "
    "that server's address at most (`base_url`)."
)
AS_SENT = (
    "A hash of the system prompt and of the tools as each side's model was sent them. A "
    "file holds the benchmark's policy text, its own hashes and versions of its tasks "
    "and rules (`language_context`, where a conversation has one) and the messages of "
    "each conversation. The prompt the client builds, with the tools written into it, is "
    "not among the messages."
)
RAN_ON = (
    "The Python and the library versions of the benchmark's own environment, which is "
    "apart from this project's. A file names the benchmark's commit and no version of "
    "anything it ran on, and `worked_out_with` here is the Python that counted, not the "
    "one that ran the benchmark."
)
# What has to be the same in files that are counted together.
SAME = ("benchmark_commit", "domain", "trials", "seed", "max_steps", "max_errors")
SAME += ("agent", "customer")
READ_WITH = (
    (
        "A pass is the benchmark's own reward of 1 for the conversation. A conversation "
        "that ended on a full context was scored by the benchmark on what had been done "
        "up to then. A conversation the benchmark gave no reward is counted under "
        "`not_scored`, apart from the fails, and a pass is counted out of the "
        "conversations that were scored."
    ),
    (
        "Ended on a full context: the conversation's last message is marked "
        "`context_overflow`, which the client writes when a side's prompt no longer fits "
        "the context length the run was given. That limit is this machine's, and a "
        "longer context would let such a conversation go on. A side that is not called "
        "through the client is never marked: `a_full_context_is_marked_for` names the "
        "sides that are."
    ),
    (
        f"A task expects a hand-over where its evaluation criteria list the action "
        f"`{TRANSFER}` for the agent. `scored_on` gives the benchmark's own reward basis "
        "for the tasks of each group."
    ),
    (
        "A tool the agent does not have: the client marked the call `unknown_tool`, "
        "because it names no tool the agent was given. The benchmark's 'not found' "
        "answers to the agent are counted beside it from the benchmark's own messages. "
        "These counts are over every conversation of a file, scored or not."
    ),
)


def results_file(path: Path) -> Path:
    file = path / "results.json" if path.is_dir() else path
    if not file.is_file():
        raise SystemExit(f"{path} is not a results file, and holds none.")
    return file


def split_of(run: dict) -> str | None:
    """The split of the tasks the conversation's task was chosen from, where it is told."""
    chosen = (run.get("language_context") or {}).get("task_selection") or {}
    return chosen.get("task_split_name")


def made_with(held: dict) -> dict:
    """What a results file says it was made with."""
    info = held["info"]
    splits = {split_of(run) for run in held["simulations"]}

    def side(told: dict) -> dict:
        return {name: told.get(name) for name in ("implementation", "llm", "llm_args")}

    return {
        "benchmark_commit": info.get("git_commit"),
        "domain": (info.get("environment_info") or {}).get("domain_name"),
        "split": sorted(str(name) for name in splits - {None}),
        "trials": info.get("num_trials"),
        "seed": info.get("seed"),
        "max_steps": info.get("max_steps"),
        "max_errors": info.get("max_errors"),
        "agent": side(info.get("agent_info") or {}),
        "customer": side(info.get("user_info") or {}),
    }


def model(llm: object) -> str:
    """A model's name as the client is given it, without the name of who serves it."""
    name = str(llm)
    for provider in PROVIDERS:
        name = name.removeprefix(provider)
    return name


def through_the_client(made: dict) -> dict[str, bool]:
    """For each side, whether the file says it was called through this project's client."""
    return {
        side: made[side]["implementation"] in names for side, names in THROUGH_THE_CLIENT.items()
    }


def how_called(made: dict) -> str:
    marked = through_the_client(made)
    run_as = {side: f"`{made[side]['implementation']}`" for side in marked}
    if all(marked.values()):
        return "each side is called through this project's client"
    if not any(marked.values()):
        return (
            "neither side is called through this project's client (the agent is run as "
            f"{run_as['agent']} and the simulated customer as {run_as['customer']})"
        )
    inside, outside = sorted(marked, key=lambda side: not marked[side])
    return (
        f"the {SPOKEN[inside]} is called through this project's client and the "
        f"{SPOKEN[outside]} is not (it is run as {run_as[outside]})"
    )


def context_given(made: dict) -> str:
    sizes = {side: (made[side]["llm_args"] or {}).get("num_ctx") for side in SPOKEN}
    if not all(isinstance(size, int) for size in sizes.values()):
        return ""
    if sizes["agent"] == sizes["customer"]:
        return f" with a context of {sizes['agent']:,} tokens"
    return (
        f" with a context of {sizes['agent']:,} tokens for the agent and "
        f"{sizes['customer']:,} for the simulated customer"
    )


def not_comparable(made: dict) -> str:
    """The first note: what the counts were made with, and that they are not a score."""
    agent, customer = model(made["agent"]["llm"]), model(made["customer"]["llm"])
    who = (
        f"the simulated customer is the same model as the agent ({agent})"
        if agent == customer
        else f"the agent is {agent} and the simulated customer is {customer}"
    )
    times = "once" if made["trials"] == 1 else f"{made['trials']} times"
    note = (
        "These counts are not comparable with published scores. Here "
        f"{who}, {how_called(made)}{context_given(made)}, and each task was run {times} "
        "with one seed."
    )
    if made["agent"]["implementation"] == TOLD_THE_STEPS:
        note += (
            f" The agent was run as `{TOLD_THE_STEPS}`, which is told the steps that solve "
            "each task, so nothing here is a count of what the agent does when it is not "
            "told them."
        )
    outside = [SPOKEN[side] for side, marked in through_the_client(made).items() if not marked]
    if outside:
        note += (
            " Only the client marks a call to a tool a side lacks and a prompt that no "
            f"longer fits, so neither is counted for the {' or the '.join(outside)}."
        )
    return note + (
        " Whether the customer's side was played as a customer would act is not checked "
        "here, so a task that failed is not shown to have failed because of the agent "
        "alone."
    )


def seeds(runs: list[dict], of_the_run: object) -> dict[str, int]:
    """The seeds a file holds with its conversations, counted and not listed."""
    held = [run.get("seed") for run in runs]
    return {
        "conversations": len(held),
        "with_a_seed": sum(1 for seed in held if seed is not None),
        "distinct_values": len({seed for seed in held if seed is not None}),
        "equal_to_the_runs_seed": sum(
            1 for seed in held if seed is not None and seed == of_the_run
        ),
    }


def seeds_held(made: dict, held: dict[str, int]) -> str:
    """What the files hold of seeds, for the note on the seed the model was called with."""
    if not held["with_a_seed"]:
        return f"The results hold the run's seed ({made['seed']}) and none with a conversation"
    values = "value" if held["distinct_values"] == 1 else "values"
    return (
        f"The results hold the run's seed ({made['seed']}) and a seed with "
        f"{held['with_a_seed']:,} of the {held['conversations']:,} conversations "
        f"({held['distinct_values']:,} {values}, {held['equal_to_the_runs_seed']:,} of the "
        "conversations with the run's own)"
    )


def not_recorded(made: dict, held: dict[str, int]) -> list[str]:
    """What a label for the counts needs and a results file does not hold.

    `held` counts the seeds the conversations of all the files carry.
    """
    missing = [
        "The commit of this project's code the run was made from.",
        "The model's quantisation and digest, and the version of Ollama that served it.",
    ]

    def without(option: str) -> str:
        sides = [SPOKEN[side] for side in SPOKEN if option not in (made[side]["llm_args"] or {})]
        return " and the ".join(sides)

    options = {"think": "Whether the model was thinking", "temperature": "The temperature"}
    for option, name in options.items():
        if without(option):
            missing.append(
                f"{name}, for the {without(option)}: `{option}` is not among the "
                "options the run was given (`llm_args`), so the setting of the code that "
                "made the run applied, and the file does not say what it was."
            )
    if without("seed"):
        missing.append(
            f"The seed the model was called with, for the {without('seed')}: `seed` is "
            f"not among the options the run was given (`llm_args`). {seeds_held(made, held)}"
            ". The seed in `made_with` is the run's. No request to a model is kept, so "
            "which seed went out with one, the conversation's, the run's or the default "
            "of the code that made the run, is not in a file."
        )
    return [*missing, SERVER, AS_SENT, RAN_ON]


def which_tasks(made: dict, by_split: dict[str, int]) -> dict:
    """The benchmark's version and base set, where known here, and the tasks counted."""
    known = BENCHMARK.get(made["benchmark_commit"]) or {}
    return {
        "commit": made["benchmark_commit"],
        "version": known.get("version"),
        "base_set_by_split": (known.get("base_set") or {}).get(made["domain"]),
        "tasks_counted_by_split": by_split,
    }


def several(counts: dict[str, int]) -> str:
    """Counts by name as words: '74 train and 40 test'."""
    said = [f"{count:,} {name}" for name, count in counts.items()]
    return " and ".join([", ".join(said[:-1]), said[-1]] if len(said) > 1 else said)


def tasks_held(made: dict, by_split: dict[str, int]) -> str:
    """The end of the first note: which tasks these are, of which version."""
    told = which_tasks(made, by_split)
    counted = sum(by_split.values())
    if told["version"] is None:
        return (
            f" The files name the benchmark's commit ({str(told['commit'])[:7]}) and no "
            "version. Which version that commit is, and whether these tasks are its base "
            "set, is not known to this script, so the note does not say."
        )
    base = told["base_set_by_split"]
    at = f"version {told['version']} of the benchmark (commit {told['commit'][:7]})"
    if base and by_split == base:
        tasks = (
            f" The files hold the {counted:,} tasks of the {made['domain']} base set, "
            f"which is its {' and '.join(base)} splits ({several(base)}), at {at}."
        )
    elif base:
        tasks = (
            f" The files hold {counted:,} tasks of the {made['domain']} tasks at {at}, by "
            f"split {several(by_split)}: not the whole base set, which is "
            f"{sum(base.values()):,} tasks ({several(base)})."
        )
    else:
        tasks = (
            f" The files hold {counted:,} tasks of the {made['domain']} tasks at {at}. "
            "The size of that domain's base set is not known to this script."
        )
    return f"{tasks} {BENCHMARK[told['commit']]['against_earlier_versions']}"


def scored(run: dict) -> bool:
    """Whether the benchmark gave the conversation a reward at all."""
    return (run.get("reward_info") or {}).get("reward") is not None


def passed(run: dict) -> bool:
    return scored(run) and abs(run["reward_info"]["reward"] - 1) <= 1e-6


def marked_full(message: dict) -> bool:
    raw = message.get("raw_data")
    return isinstance(raw, dict) and bool(raw.get("context_overflow"))


def how_ended(run: dict) -> str:
    """The benchmark's reason, or a full context where the last message is marked as one."""
    messages = run.get("messages") or []
    if any(marked_full(message) for message in messages[:-1]):
        raise SystemExit(
            f"A conversation of {run['task_id']} goes on after a message marked as a full "
            "context, which the run script does not allow."
        )
    if messages and marked_full(messages[-1]):
        return f"context_full_{SIDES.get(messages[-1]['role'], messages[-1]['role'])}"
    return str(run["termination_reason"])


def expects_a_hand_over(task: dict) -> bool:
    actions = (task.get("evaluation_criteria") or {}).get("actions") or []
    return any(a["name"] == TRANSFER and a.get("requestor") == "assistant" for a in actions)


def scored_on(task: dict) -> str:
    basis = (task.get("evaluation_criteria") or {}).get("reward_basis") or []
    return ", ".join(sorted(basis)) or "nothing"


def tally(names: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(names).items()))


def tools_not_there(runs: list[dict], role: str, marked: bool) -> dict:
    """Calls by one side that name a tool it was not given, as the client marked them.

    A side that was not called through the client has no such mark, so only the calls
    it made and the benchmark's own "not found" answers are counted for it.
    """
    unknown = CallStatus.UNKNOWN_TOOL.value
    named: list[str] = []
    tasks, made, not_found = set(), 0, 0
    for run in runs:
        for message in run.get("messages") or []:
            if message["role"] == "tool":
                not_found += message.get("requestor") == role and bool(
                    NOT_FOUND.fullmatch(message.get("content") or "")
                )
            if message["role"] != role:
                continue
            made += len(message.get("tool_calls") or [])
            if not marked:
                continue
            rejected = (message.get("raw_data") or {}).get("rejected_calls") or []
            names = [str(call["name"]) for call in rejected if call["status"] == unknown]
            named += names
            if names:
                tasks.add(run["task_id"])
    from_the_benchmark = {
        "of_calls_made": made,
        "answered_not_found_by_the_benchmark": not_found,
    }
    if not marked:
        return {"not_counted": NOT_MARKED} | from_the_benchmark
    by_tool = Counter(named)
    return (
        {"calls": len(named), "tasks_with_one": {"count": len(tasks), "of": len(runs)}}
        | from_the_benchmark
        | {"by_tool": dict(sorted(by_tool.items(), key=lambda one: (-one[1], one[0])))}
    )


def outcomes(runs: list[dict]) -> dict:
    without = [run for run in runs if not scored(run)]
    won = [run for run in runs if passed(run)]
    return {
        "tasks": len(runs),
        "not_scored": {
            "count": len(without),
            "ended": tally([how_ended(run) for run in without]),
        },
        "passed": {"count": len(won), "of": len(runs) - len(without)},
        "ended": tally([how_ended(run) for run in runs]),
        "passed_ended": tally([how_ended(run) for run in won]),
    }


def counted(runs: list[dict], tasks: dict[str, dict], marked: dict[str, bool]) -> dict:
    """Every count for one set of conversations, each with its task.

    `marked` says, for each side, whether it was called through the client.
    """
    groups: dict[str, list[dict]] = {HAND_OVER: [], NO_HAND_OVER: []}
    for run in runs:
        expects = expects_a_hand_over(tasks[run["task_id"]])
        groups[HAND_OVER if expects else NO_HAND_OVER].append(run)
    return (
        outcomes(runs)
        | {
            "a_full_context_is_marked_for": [side for side in SPOKEN if marked[side]],
            "termination_reasons": tally([str(run["termination_reason"]) for run in runs]),
            "by_what_the_task_expects": {
                name: outcomes(group)
                | {"scored_on": tally([scored_on(tasks[run["task_id"]]) for run in group])}
                for name, group in groups.items()
            },
        }
        | {
            f"tools_the_{name}_does_not_have": tools_not_there(runs, role, marked[name])
            for role, name in SIDES.items()
        }
    )


def read(file: Path) -> tuple[dict, list[dict], dict[str, dict]]:
    """A results file: what it was made with, its conversations and its tasks by id."""
    held = json.loads(file.read_text(encoding="utf-8"))
    tasks = {task["id"]: task for task in held["tasks"]}
    runs = held["simulations"]
    ids = [run["task_id"] for run in runs]
    twice = sorted(i for i, times in Counter(ids).items() if times > 1)
    if twice:
        raise SystemExit(
            f"{file} holds more than one conversation for {twice[0]}. This counts one "
            "trial of each task."
        )
    lost = sorted(set(ids) - tasks.keys())
    if lost:
        raise SystemExit(f"{file} holds a conversation for {lost[0]} and not the task.")
    return made_with(held), runs, tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "results", type=data_path, nargs="+", help="run folders or their results.json"
    )
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    at = commit()
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        if not at or at.endswith("-changed"):
            raise SystemExit(
                "This code is not at a commit with nothing changed, so the counts could not "
                "be worked out again."
            )
    files = [results_file(path) for path in args.results]
    names = [file.parent.name for file in files]
    if len(set(names)) != len(names):
        raise SystemExit("Two of the results are in folders of one name, and are told apart by it.")
    each: dict[str, dict] = {}
    all_runs: list[dict] = []
    all_tasks: dict[str, dict] = {}
    first: dict = {}
    for name, file in zip(names, files, strict=True):
        made, runs, tasks = read(file)
        first = first or made
        differ = [key for key in SAME if made[key] != first[key]]
        if differ:
            raise SystemExit(
                f"{name} was not made with the same {', '.join(differ)} as {names[0]}, so "
                "the two are not counted together."
            )
        shared = sorted({run["task_id"] for run in runs} & {run["task_id"] for run in all_runs})
        if shared:
            raise SystemExit(f"{shared[0]} is in more than one of the results.")
        each[name] = {
            "results_sha256": file_hash(file),
            "made_with": made,
            "conversation_seeds": seeds(runs, made["seed"]),
            "tasks_in_the_file": len(tasks),
        } | counted(runs, tasks, through_the_client(made))
        all_runs += runs
        all_tasks |= tasks
    by_split = dict(Counter(str(split_of(run) or "no split named") for run in all_runs))
    result = {
        "read_with": [not_comparable(first) + tasks_held(first, by_split), *READ_WITH],
        "counted_at_commit": at,
        "benchmark": which_tasks(first, by_split),
        "not_recorded": not_recorded(first, seeds(all_runs, first["seed"])),
        "worked_out_with": {"python": platform.python_version()},
        "each": each,
        "all_together": {"results": names}
        | counted(all_runs, all_tasks, through_the_client(first)),
    }
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
