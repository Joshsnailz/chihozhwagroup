"""What τ²-bench result files hold, counted from small made-up files."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"
SIDE = {"llm": "subject:8b", "llm_args": {"num_ctx": 12288, "base_url": "http://localhost:1"}}
INFO = {
    "git_commit": "bench-commit",
    "num_trials": 1,
    "seed": 300,
    "max_steps": 200,
    "max_errors": 10,
    "environment_info": {"domain_name": "telecom", "policy": "a long policy"},
    "agent_info": SIDE | {"implementation": "ollama_client"},
    "user_info": SIDE | {"implementation": "ollama_client_user"},
}


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def task(name: str, hand_over: bool = False, by: str = "assistant") -> dict:
    fix = {"name": "toggle_data", "requestor": "user"}
    transfer = {"name": "transfer_to_human_agents", "requestor": by}
    basis = ["ENV_ASSERTION", "ACTION"] if hand_over else ["ENV_ASSERTION"]
    criteria = {"actions": [fix, *([transfer] if hand_over else [])], "reward_basis": basis}
    return {"id": name, "evaluation_criteria": criteria}


def says(role: str, text: str = "words", **more) -> dict:
    return {"role": role, "content": text, "tool_calls": None, "raw_data": None} | more


def calls(role: str, *names: str, unknown: tuple[str, ...] = (), malformed: int = 0) -> dict:
    """A message that makes these calls, some of them to tools the side was not given."""
    rejected = [{"name": name, "status": "unknown_tool", "problem": "not there"} for name in names]
    rejected = [call for call in rejected if call["name"] in unknown]
    rejected += [{"name": None, "status": "malformed", "problem": "not JSON"}] * malformed
    made = [{"name": name, "arguments": {}, "requestor": role} for name in names]
    return says(role, "", tool_calls=made, raw_data={"rejected_calls": rejected})


def answer(role: str, text: str, error: bool = False) -> dict:
    return {"role": "tool", "content": text, "requestor": role, "error": error}


def not_found(role: str, name: str) -> dict:
    return answer(role, f"Error: Tool '{name}' not found.", error=True)


def conversation(name: str, reward: float, reason: str, messages: list[dict], split: str) -> dict:
    return {
        "task_id": name,
        "trial": 0,
        "termination_reason": reason,
        "reward_info": {"reward": reward},
        "messages": [says("assistant", "Hi! How can I help you today?"), *messages],
        "language_context": {"task_selection": {"task_split_name": split}},
    }


FULL = says("assistant", "I am not able to continue.", raw_data={"context_overflow": True})
TEST_TASKS = [
    task("fix-1"),
    task("fix-2"),
    task("fix-3"),
    task("hand-1", True),
    task("hand-2", True),
]
TEST = [
    # The agent calls a tool of the customer's phone twice and one of its own, and the
    # conversation ends on too many errors.
    conversation(
        "fix-1",
        0.0,
        "too_many_errors",
        [
            says("user"),
            calls("assistant", "run_speed_test", "get_details", unknown=("run_speed_test",)),
            not_found("assistant", "run_speed_test"),
            answer("assistant", "{}"),
            calls("assistant", "run_speed_test", unknown=("run_speed_test",)),
            not_found("assistant", "run_speed_test"),
        ],
        "test",
    ),
    # The agent's prompt no longer fits: the benchmark files it as the agent stopping.
    conversation(
        "fix-2",
        0.0,
        "agent_stop",
        [
            says("user"),
            calls("assistant", "check_status_bar", unknown=("check_status_bar",)),
            not_found("assistant", "check_status_bar"),
            FULL,
        ],
        "test",
    ),
    # The agent stops of itself, with nothing marked. A call that is not JSON names no
    # tool, and an error that is not "not found" is not one either.
    conversation(
        "fix-3",
        0.0,
        "agent_stop",
        [
            says("user"),
            calls("assistant", "get_details", malformed=1),
            answer("assistant", "Error: Customer not found or ambiguous", error=True),
            says("assistant", "Goodbye."),
        ],
        "test",
    ),
    conversation(
        "hand-1",
        1.0,
        "user_stop",
        [says("user"), calls("assistant", "transfer_to_human_agents"), says("user", "###STOP###")],
        "test",
    ),
    conversation("hand-2", 0.0, "max_steps", [says("user")], "test"),
]
TRAIN_TASKS = [task("fix-4"), task("hand-3", True)]
TRAIN = [
    # The customer's prompt no longer fits, and the customer called a tool it lacks.
    conversation(
        "fix-4",
        0.0,
        "user_stop",
        [
            calls("user", "resume_line", unknown=("resume_line",)),
            not_found("user", "resume_line"),
            says("user", "###STOP###", raw_data={"context_overflow": True}),
        ],
        "train",
    ),
    conversation("hand-3", 1.0, "user_stop", [says("user", "###STOP###")], "train"),
]


def write(folder: Path, tasks: list[dict], runs: list[dict], **info) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    held = {"info": INFO | info, "tasks": tasks, "simulations": runs}
    (folder / "results.json").write_text(json.dumps(held))
    return folder


@pytest.fixture
def results(tmp_path, monkeypatch):
    module = script("tau2_counts")
    monkeypatch.setattr(module, "commit", lambda: "abc")
    test = write(tmp_path / "bench" / "run-test", TEST_TASKS, TEST)
    train = write(tmp_path / "bench" / "run-train", TRAIN_TASKS, TRAIN)
    return module, test, train


def counts(module, monkeypatch, capsys, *command: str) -> dict:
    monkeypatch.setattr(sys, "argv", ["tau2_counts.py", *command])
    module.main()
    return json.loads(capsys.readouterr().out)


def stops(module, monkeypatch, command: list[str], message: str) -> None:
    monkeypatch.setattr(sys, "argv", ["tau2_counts.py", *command])
    with pytest.raises(SystemExit, match=message):
        module.main()


def test_passes_and_endings_are_counted_for_each_file(results, monkeypatch, capsys):
    module, test, train = results
    # A folder or its file is taken.
    result = counts(module, monkeypatch, capsys, str(test), str(train / "results.json"))
    assert list(result["each"]) == ["run-test", "run-train"]
    found = result["each"]["run-test"]
    assert (found["tasks_in_the_file"], found["tasks"]) == (5, 5)
    assert found["passed"] == {"count": 1, "of": 5}
    assert found["not_scored"] == {"count": 0, "ended": {}}
    # Both sides were called through the client, so either can be marked.
    assert found["a_full_context_is_marked_for"] == ["agent", "customer"]
    # The marked conversation is a full context. The agent's other stop stays the
    # benchmark's own reason, and the benchmark's reasons are given unchanged beside.
    assert found["ended"] == {
        "agent_stop": 1,
        "context_full_agent": 1,
        "max_steps": 1,
        "too_many_errors": 1,
        "user_stop": 1,
    }
    assert found["termination_reasons"] == {
        "agent_stop": 2,
        "max_steps": 1,
        "too_many_errors": 1,
        "user_stop": 1,
    }
    assert found["passed_ended"] == {"user_stop": 1}
    other = result["each"]["run-train"]
    assert other["passed"] == {"count": 1, "of": 2}
    assert other["ended"] == {"context_full_customer": 1, "user_stop": 1}
    assert other["termination_reasons"] == {"user_stop": 2}


def test_passes_are_split_by_whether_the_task_expects_a_hand_over(results, monkeypatch, capsys):
    module, test, train = results
    result = counts(module, monkeypatch, capsys, str(test), str(train))
    groups = result["each"]["run-test"]["by_what_the_task_expects"]
    assert groups["a_hand_over_to_a_person"] == {
        "tasks": 2,
        "not_scored": {"count": 0, "ended": {}},
        "passed": {"count": 1, "of": 2},
        "ended": {"max_steps": 1, "user_stop": 1},
        "passed_ended": {"user_stop": 1},
        "scored_on": {"ACTION, ENV_ASSERTION": 2},
    }
    assert groups["no_hand_over"]["passed"] == {"count": 0, "of": 3}
    assert groups["no_hand_over"]["scored_on"] == {"ENV_ASSERTION": 3}
    together = result["all_together"]
    assert together["results"] == ["run-test", "run-train"]
    assert (together["tasks"], together["passed"]) == (7, {"count": 2, "of": 7})
    assert together["by_what_the_task_expects"]["a_hand_over_to_a_person"]["passed"] == {
        "count": 2,
        "of": 3,
    }
    assert together["by_what_the_task_expects"]["no_hand_over"]["passed"] == {"count": 0, "of": 4}
    assert together["ended"] == {
        "agent_stop": 1,
        "context_full_agent": 1,
        "context_full_customer": 1,
        "max_steps": 1,
        "too_many_errors": 1,
        "user_stop": 2,
    }


def test_calls_to_tools_a_side_does_not_have_are_counted_for_each_side(
    results, monkeypatch, capsys
):
    module, test, train = results
    result = counts(module, monkeypatch, capsys, str(test), str(train))
    agent = result["each"]["run-test"]["tools_the_agent_does_not_have"]
    # Three calls in two of the five tasks. The agent made six calls in all: the
    # malformed one was never a call, and its error is not a "not found".
    assert agent == {
        "calls": 3,
        "tasks_with_one": {"count": 2, "of": 5},
        "of_calls_made": 6,
        "answered_not_found_by_the_benchmark": 3,
        "by_tool": {"run_speed_test": 2, "check_status_bar": 1},
    }
    assert result["each"]["run-test"]["tools_the_customer_does_not_have"]["calls"] == 0
    customer = result["each"]["run-train"]["tools_the_customer_does_not_have"]
    assert customer == {
        "calls": 1,
        "tasks_with_one": {"count": 1, "of": 2},
        "of_calls_made": 1,
        "answered_not_found_by_the_benchmark": 1,
        "by_tool": {"resume_line": 1},
    }
    # The customer's call is not the agent's.
    assert result["each"]["run-train"]["tools_the_agent_does_not_have"]["calls"] == 0
    assert result["all_together"]["tools_the_agent_does_not_have"]["tasks_with_one"] == {
        "count": 2,
        "of": 7,
    }


def test_the_output_says_what_the_files_were_made_with_and_that_it_is_no_score(
    results, monkeypatch, capsys, tmp_path
):
    module, test, train = results
    out = tmp_path / "kept" / "counts.json"
    printed = counts(module, monkeypatch, capsys, str(test), str(train), "--out", str(out))
    result = json.loads(out.read_text())
    assert result == printed and result["counted_at_commit"] == "abc"
    first = result["read_with"][0]
    assert first.startswith("These counts are not comparable with published scores.")
    assert "the simulated customer is the same model as the agent (subject:8b)" in first
    assert "a context of 12,288 tokens" in first and "each task was run once" in first
    # The benchmark's commit is not one this script knows the version of, and it says so.
    assert first.endswith(
        "The files name the benchmark's commit (bench-c) and no version. Which version "
        "that commit is, and whether these tasks are its base set, is not known to this "
        "script, so the note does not say."
    )
    assert result["benchmark"] == {
        "commit": "bench-commit",
        "version": None,
        "base_set_by_split": None,
        "tasks_counted_by_split": {"test": 5, "train": 2},
    }
    made = result["each"]["run-train"]["made_with"]
    assert made == {
        "benchmark_commit": "bench-commit",
        "domain": "telecom",
        "split": ["train"],
        "trials": 1,
        "seed": 300,
        "max_steps": 200,
        "max_errors": 10,
        "agent": SIDE | {"implementation": "ollama_client"},
        "customer": SIDE | {"implementation": "ollama_client_user"},
    }
    assert result["each"]["run-test"]["results_sha256"] == module.file_hash(test / "results.json")
    # Counts only, and nothing of what was said or of the policy.
    text = json.dumps({key: value for key, value in result.items() if key != "read_with"})
    assert "share" not in text and "a long policy" not in text and "How can I help" not in text
    stops(module, monkeypatch, [str(test), "--out", str(out)], "is not written over")
    for at in ("abc-changed", None):
        monkeypatch.setattr(module, "commit", lambda at=at: at)
        other = tmp_path / "other.json"
        stops(module, monkeypatch, [str(test), "--out", str(other)], "nothing changed")
        assert not other.exists()


def test_the_first_note_says_which_tasks_of_which_version_the_files_hold(
    results, monkeypatch, capsys, tmp_path
):
    module, _, _ = results
    known = "a" * 40
    told = {
        "version": "9.1.0",
        "base_set": {"telecom": {"train": 2, "test": 5}},
        "against_earlier_versions": "Not the tasks of an earlier version.",
    }
    monkeypatch.setitem(module.BENCHMARK, known, told)
    test = write(tmp_path / "known" / "run-test", TEST_TASKS, TEST, git_commit=known)
    train = write(tmp_path / "known" / "run-train", TRAIN_TASKS, TRAIN, git_commit=known)
    # Both splits of the base set, each with the number of tasks the benchmark has in it.
    whole = counts(module, monkeypatch, capsys, str(test), str(train))
    assert whole["read_with"][0].endswith(
        "alone. The files hold the 7 tasks of the telecom base set, which is its train "
        "and test splits (2 train and 5 test), at version 9.1.0 of the benchmark (commit "
        "aaaaaaa). Not the tasks of an earlier version."
    )
    assert whole["benchmark"] == {
        "commit": known,
        "version": "9.1.0",
        "base_set_by_split": {"train": 2, "test": 5},
        "tasks_counted_by_split": {"test": 5, "train": 2},
    }
    # One split alone is not the base set, and the note says how much of it this is.
    part = counts(module, monkeypatch, capsys, str(test))
    assert part["read_with"][0].endswith(
        "The files hold 5 tasks of the telecom tasks at version 9.1.0 of the benchmark "
        "(commit aaaaaaa), by split 5 test: not the whole base set, which is 7 tasks (2 "
        "train and 5 test). Not the tasks of an earlier version."
    )
    # A split with fewer tasks than the benchmark has in it is not the base set either.
    short = write(tmp_path / "short" / "run-test", TEST_TASKS[:2], TEST[:2], git_commit=known)
    fewer = counts(module, monkeypatch, capsys, str(short), str(train))["read_with"][0]
    assert "by split 2 test and 2 train: not the whole base set, which is 7 tasks" in fewer
    # Another domain at a commit that is known: the version is said, and no base set.
    other = INFO["environment_info"] | {"domain_name": "retail"}
    retail = write(
        tmp_path / "retail" / "run-test", TEST_TASKS, TEST, git_commit=known, environment_info=other
    )
    elsewhere = counts(module, monkeypatch, capsys, str(retail))
    assert elsewhere["read_with"][0].endswith(
        "The files hold 5 tasks of the retail tasks at version 9.1.0 of the benchmark "
        "(commit aaaaaaa). The size of that domain's base set is not known to this script. "
        "Not the tasks of an earlier version."
    )
    assert elsewhere["benchmark"]["base_set_by_split"] is None
    # What is kept for the commit the project ran the benchmark at.
    kept = module.BENCHMARK["eb922f20204e3ed2e639699c87c6844f294d48e2"]
    assert kept["version"] == "2.0.0" and kept["base_set"] == {"telecom": {"train": 74, "test": 40}}
    assert sum(kept["base_set"]["telecom"].values()) == 114
    assert "not input-identical to one of an earlier version" in kept["against_earlier_versions"]


def made_with(agent: dict, customer: dict) -> dict:
    """What a file says of its two sides, each with the client's name unless another is given."""
    by = {"implementation": "ollama_client", "llm": "subject:8b", "llm_args": None}
    with_ = {"implementation": "ollama_client_user", "llm": "subject:8b", "llm_args": None}
    return {"agent": by | agent, "customer": with_ | customer, "trials": 1}


def test_another_model_for_the_customer_is_named(results):
    module, _, _ = results
    note = module.not_comparable(made_with({}, {"llm": "other:70b", "llm_args": {}}))
    assert "the agent is subject:8b and the simulated customer is other:70b" in note
    assert "each side is called through this project's client, and" in note
    assert "context of" not in note and "not comparable with published scores" in note
    # Each side's context is given where the two were given different ones.
    sizes = made_with({"llm_args": {"num_ctx": 12288}}, {"llm_args": {"num_ctx": 8192}})
    assert (
        "a context of 12,288 tokens for the agent and 8,192 for the simulated customer"
        in module.not_comparable(sizes)
    )


def test_a_model_named_with_who_serves_it_is_the_same_model(results):
    module, _, _ = results
    assert module.model("ollama_chat/subject:8b") == module.model("ollama/subject:8b")
    assert module.model("subject:8b") == "subject:8b"
    note = module.not_comparable(made_with({}, {"llm": "ollama_chat/subject:8b"}))
    assert "the simulated customer is the same model as the agent (subject:8b)" in note
    assert "ollama_chat" not in note
    other = module.not_comparable(made_with({"llm": "ollama/subject:8b"}, {"llm": "other:70b"}))
    assert "the agent is subject:8b and the simulated customer is other:70b" in other


# A customer played by the benchmark's own simulator: what it keeps of a message is the
# serving library's answer, with none of the client's marks.
OWN = {"id": "chatcmpl-1", "choices": [], "usage": {}}
SIMULATOR = SIDE | {"implementation": "user_simulator", "llm": "ollama_chat/subject:8b"}
SIMULATED = [
    conversation(
        "fix-4",
        0.0,
        "user_stop",
        [
            says("user", "", tool_calls=[{"name": "resume_line", "arguments": {}}], raw_data=OWN),
            not_found("user", "resume_line"),
            calls("assistant", "run_speed_test", unknown=("run_speed_test",)),
            not_found("assistant", "run_speed_test"),
            says("user", "###STOP###", raw_data=OWN),
        ],
        "train",
    ),
    conversation("hand-3", 1.0, "user_stop", [says("user", "###STOP###", raw_data=OWN)], "train"),
]


def test_a_side_not_called_through_the_client_is_said_and_its_marks_are_not_counted(
    results, monkeypatch, capsys, tmp_path
):
    module, _, _ = results
    folder = write(
        tmp_path / "simulated" / "run-train", TRAIN_TASKS, SIMULATED, user_info=SIMULATOR
    )
    result = counts(module, monkeypatch, capsys, str(folder))
    first = result["read_with"][0]
    # The same model under the name of who serves it, and not called as the agent is.
    assert "the simulated customer is the same model as the agent (subject:8b)" in first
    assert (
        "the agent is called through this project's client and the simulated customer is "
        "not (it is run as `user_simulator`)" in first
    )
    assert "each side is called" not in first
    assert "so neither is counted for the simulated customer." in first
    found = result["each"]["run-train"]
    # The customer called a tool it lacks. With no mark for it there is no count of such
    # calls, and no zero: only what the benchmark's own messages show.
    assert found["tools_the_customer_does_not_have"] == {
        "not_counted": module.NOT_MARKED,
        "of_calls_made": 1,
        "answered_not_found_by_the_benchmark": 1,
    }
    assert found["tools_the_agent_does_not_have"]["calls"] == 1
    assert found["a_full_context_is_marked_for"] == ["agent"]
    assert result["all_together"]["a_full_context_is_marked_for"] == ["agent"]
    assert "not_counted" in result["all_together"]["tools_the_customer_does_not_have"]
    # Neither side through the client: neither side's calls are counted.
    own_agent = SIDE | {"implementation": "llm_agent", "llm": "ollama_chat/subject:8b"}
    neither = write(
        tmp_path / "neither" / "run-train",
        TRAIN_TASKS,
        SIMULATED,
        user_info=SIMULATOR,
        agent_info=own_agent,
    )
    result = counts(module, monkeypatch, capsys, str(neither))
    first = result["read_with"][0]
    assert (
        "neither side is called through this project's client (the agent is run as "
        "`llm_agent` and the simulated customer as `user_simulator`)" in first
    )
    assert "neither is counted for the agent or the simulated customer." in first
    found = result["each"]["run-train"]
    assert found["a_full_context_is_marked_for"] == []
    assert found["tools_the_agent_does_not_have"] == {
        "not_counted": module.NOT_MARKED,
        "of_calls_made": 1,
        "answered_not_found_by_the_benchmark": 1,
    }
    # A file whose customer was called another way is not counted with one whose was not.
    test = tmp_path / "bench" / "run-test"
    stops(module, monkeypatch, [str(test), str(folder)], "not made with the same customer")


def test_a_conversation_with_no_reward_is_counted_apart_from_the_fails(
    results, monkeypatch, capsys, tmp_path
):
    module, _, _ = results
    # The benchmark filed two conversations as its own errors: no reward, nothing said.
    broken = {"trial": 0, "termination_reason": "infrastructure_error", "messages": []}
    runs = [
        TEST[0],
        TEST[3],
        broken | {"task_id": "fix-2", "reward_info": None},
        broken | {"task_id": "hand-2", "reward_info": {"reward": None}, "messages": None},
    ]
    folder = write(tmp_path / "errors" / "run-test", TEST_TASKS, runs)
    found = counts(module, monkeypatch, capsys, str(folder))["each"]["run-test"]
    assert (found["tasks_in_the_file"], found["tasks"]) == (5, 4)
    assert found["not_scored"] == {"count": 2, "ended": {"infrastructure_error": 2}}
    # One pass of the two that were scored, not of four.
    assert found["passed"] == {"count": 1, "of": 2}
    assert found["ended"] == {"infrastructure_error": 2, "too_many_errors": 1, "user_stop": 1}
    groups = found["by_what_the_task_expects"]
    assert groups["a_hand_over_to_a_person"]["passed"] == {"count": 1, "of": 1}
    assert groups["a_hand_over_to_a_person"]["not_scored"]["count"] == 1
    assert groups["no_hand_over"]["passed"] == {"count": 0, "of": 1}
    assert groups["no_hand_over"]["not_scored"]["count"] == 1
    # The calls are counted over every conversation in the file.
    assert found["tools_the_agent_does_not_have"]["tasks_with_one"] == {"count": 1, "of": 4}
    assert any("`not_scored`, apart from the fails" in note for note in module.READ_WITH)
    # A reward of nought is a fail, and scored.
    assert module.scored(TEST[0]) and not module.passed(TEST[0])


def test_an_agent_that_was_told_the_steps_is_named(results, monkeypatch, capsys, tmp_path):
    module, test, _ = results
    assert "told the steps" not in counts(module, monkeypatch, capsys, str(test))["read_with"][0]
    told = SIDE | {"implementation": "ollama_client_gt"}
    folder = write(tmp_path / "told" / "run-test", TEST_TASKS, TEST, agent_info=told)
    result = counts(module, monkeypatch, capsys, str(folder))
    first = result["read_with"][0]
    assert "The agent was run as `ollama_client_gt`, which is told the steps" in first
    # It is still the client that calls it, so its marks are counted.
    assert "each side is called through this project's client" in first
    found = result["each"]["run-test"]
    assert found["tools_the_agent_does_not_have"]["calls"] == 3
    assert found["a_full_context_is_marked_for"] == ["agent", "customer"]
    assert found["ended"]["context_full_agent"] == 1


def test_a_hand_over_listed_for_the_customer_is_not_one_the_agent_is_to_make(
    results, monkeypatch, capsys, tmp_path
):
    module, _, _ = results
    tasks = [task("fix-4"), task("hand-3", True, by="user")]
    folder = write(tmp_path / "customers" / "run-train", tasks, TRAIN)
    groups = counts(module, monkeypatch, capsys, str(folder))["each"]["run-train"][
        "by_what_the_task_expects"
    ]
    assert groups["a_hand_over_to_a_person"]["tasks"] == 0
    assert groups["no_hand_over"]["passed"] == {"count": 1, "of": 2}


def test_what_the_files_do_not_record_is_listed(results, monkeypatch, capsys, tmp_path):
    module, test, _ = results
    # Neither side was given a thinking setting, a temperature or a seed.
    result = counts(module, monkeypatch, capsys, str(test))
    missing = result["not_recorded"]
    assert len(missing) == 8
    assert "The commit of this project's code" in missing[0]
    assert "quantisation" in missing[1]
    assert missing[2].startswith("Whether the model was thinking, for the agent and the simulated")
    assert missing[3].startswith("The temperature, for the agent and the simulated customer")
    # The file holds the run's seed, and here none with a conversation. Neither is said
    # to be the seed a request carried.
    assert missing[4] == (
        "The seed the model was called with, for the agent and the simulated customer: "
        "`seed` is not among the options the run was given (`llm_args`). The results hold "
        "the run's seed (300) and none with a conversation. The seed in `made_with` is the "
        "run's. No request to a model is kept, so which seed went out with one, the "
        "conversation's, the run's or the default of the code that made the run, is not in "
        "a file."
    )
    assert result["each"]["run-test"]["conversation_seeds"] == {
        "conversations": 5,
        "with_a_seed": 0,
        "distinct_values": 0,
        "equal_to_the_runs_seed": 0,
    }
    # What no file holds, whatever the run was given.
    assert missing[5:] == [module.SERVER, module.AS_SENT, module.RAN_ON]
    assert "`OLLAMA_NUM_PARALLEL`" in module.SERVER and "(`base_url`)" in module.SERVER
    assert "A hash of the system prompt and of the tools" in module.AS_SENT
    assert "The Python and the library versions of the benchmark's own" in module.RAN_ON
    # Each conversation's own seed is counted: three with one value, which is not the
    # run's, one with the run's and one with none, and both files' conversations are in
    # the note.
    seeded = [
        run | {"seed": seed}
        for run, seed in zip(TEST, (626729, 626729, 300, 626729, None), strict=True)
    ]
    with_seeds = write(tmp_path / "seeded" / "run-test", TEST_TASKS, seeded)
    train = write(tmp_path / "seeded" / "run-train", TRAIN_TASKS, TRAIN)
    result = counts(module, monkeypatch, capsys, str(with_seeds), str(train))
    assert result["each"]["run-test"]["conversation_seeds"] == {
        "conversations": 5,
        "with_a_seed": 4,
        "distinct_values": 2,
        "equal_to_the_runs_seed": 1,
    }
    assert result["each"]["run-train"]["conversation_seeds"]["with_a_seed"] == 0
    assert (
        "The results hold the run's seed (300) and a seed with 4 of the 7 conversations (2 "
        "values, 1 of the conversations with the run's own). The seed in `made_with`"
    ) in result["not_recorded"][4]
    assert result["each"]["run-test"]["made_with"]["seed"] == 300
    # A setting a side was given is in `made_with`, and is not listed.
    given = SIDE | {"llm_args": {"num_ctx": 12288, "think": False, "temperature": 0}}
    folder = write(
        tmp_path / "given" / "run-test",
        TEST_TASKS,
        TEST,
        agent_info=given | {"implementation": "ollama_client"},
    )
    missing = counts(module, monkeypatch, capsys, str(folder))["not_recorded"]
    assert len(missing) == 8 and all("for the simulated customer:" in m for m in missing[2:4])
    assert "for the agent and the simulated customer: `seed`" in missing[4]
    both = write(
        tmp_path / "both" / "run-test",
        TEST_TASKS,
        TEST,
        agent_info=given | {"implementation": "ollama_client"},
        user_info=given | {"implementation": "ollama_client_user"},
    )
    missing = counts(module, monkeypatch, capsys, str(both))["not_recorded"]
    assert len(missing) == 6 and missing[2].startswith("The seed the model was called with")
    # A seed the run was given for each side is in `made_with`, and is not listed.
    seeded = given | {"llm_args": given["llm_args"] | {"seed": 7}}
    every = write(
        tmp_path / "every" / "run-test",
        TEST_TASKS,
        TEST,
        agent_info=seeded | {"implementation": "ollama_client"},
        user_info=seeded | {"implementation": "ollama_client_user"},
    )
    result = counts(module, monkeypatch, capsys, str(every))
    assert result["not_recorded"][2:] == [module.SERVER, module.AS_SENT, module.RAN_ON]
    assert result["each"]["run-test"]["made_with"]["agent"]["llm_args"]["seed"] == 7


def test_files_that_cannot_be_counted_or_counted_together_stop_it(results, monkeypatch, tmp_path):
    module, test, _ = results
    stops(module, monkeypatch, [str(tmp_path / "none")], "is not a results file")
    # Two conversations for one task are two trials.
    twice = write(tmp_path / "twice", TEST_TASKS, [*TEST, TEST[0]])
    stops(module, monkeypatch, [str(twice)], "more than one conversation for fix-1")
    lost = write(tmp_path / "lost", TEST_TASKS[1:], TEST)
    stops(module, monkeypatch, [str(lost)], "a conversation for fix-1 and not the task")
    # A conversation does not go on after a full context.
    on = conversation("fix-4", 0.0, "user_stop", [FULL, says("user")], "train")
    after = write(tmp_path / "after", TRAIN_TASKS, [on])
    stops(module, monkeypatch, [str(after)], "goes on after a message marked as a full context")
    # Files are counted together only where they were made alike and share no task.
    stops(module, monkeypatch, [str(test), str(test)], "folders of one name")
    again = write(tmp_path / "again" / "run-other", TEST_TASKS[:1], TEST[:1])
    stops(module, monkeypatch, [str(test), str(again)], "fix-1 is in more than one")
    other = write(tmp_path / "other" / "run-train", TRAIN_TASKS, TRAIN, seed=7, max_steps=50)
    stops(module, monkeypatch, [str(test), str(other)], "not made with the same seed, max_steps")
    side = SIDE | {"implementation": "ollama_client_user", "llm": "other:70b"}
    stronger = write(tmp_path / "stronger" / "run-train", TRAIN_TASKS, TRAIN, user_info=side)
    stops(module, monkeypatch, [str(test), str(stronger)], "not made with the same customer")
