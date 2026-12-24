"""Offline tests for the tools. log_workout writes to a temporary file, never to logs/workouts.jsonl."""

import json
from datetime import datetime
from typing import TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from fitbuddy.agents import tools as tools_module
from fitbuddy.agents.tools import calculate, get_exercise, log_workout, tools

GOOD = [{"exercise": "glute bridge", "sets": 3, "amount": "15 reps"}]


def test_tools_list():
    assert [t.name for t in tools] == [
        "search_exercises",
        "get_exercise",
        "calculate",
        "log_workout",
    ]


def test_get_exercise_one_match():
    lines = get_exercise.invoke({"name": "goblet squat"}).splitlines()
    assert lines[0] == "Dumbbell Goblet Squat (legs, dumbbells, beginner)"
    assert lines[1] == "joints: knee | 3 sets of 12"
    assert sum("Dumbbell Goblet Squat (legs" in line for line in lines) == 1


def test_get_exercise_several_and_no_match():
    many = get_exercise.invoke({"name": "curl"})
    assert many.startswith("Several exercises match 'curl': ") and many.endswith(
        "Ask which one is meant."
    )
    assert "Band Bicep Curl" in many and "Hammer Curl" in many
    assert (
        get_exercise.invoke({"name": "Deadlift Machine"})
        == "'deadlift machine' is not in the FitBuddy library."
    )


@pytest.mark.parametrize(
    ("expression", "result"),
    [
        ("3 * 12", "36"),
        ("3 * 30 + 2 * 45", "180"),
        ('"(2 + 3) / 2"', "2.5"),
        ("__import__('os')", "Invalid expression. Use numbers and + - * / ( ) only."),
        ("2 ** 10", "Invalid expression. Use numbers and + - * / ( ) only."),
        ("3 *", "Could not calculate '3 *'. Check the expression and try again."),
    ],
)
def test_calculate(expression, result):
    assert calculate.invoke({"expression": expression}) == result


def test_log_workout_refusals():
    assert (
        log_workout.invoke({"user_id": "bob", "entries": GOOD})
        == "Unknown user: bob. Users: asha, dev, mira."
    )
    assert (
        log_workout.invoke({"user_id": "asha", "entries": []})
        == "Nothing to log: no exercises were given."
    )
    assert (
        log_workout.invoke(
            {
                "user_id": "mira",
                "entries": [
                    {"exercise": "Band Row", "sets": 3, "amount": "12 reps"},
                    {"exercise": "Band Lateral Raise", "sets": 3, "amount": "12 reps"},
                ],
            }
        )
        == "Not in the library: Band Lateral Raise. Nothing was logged."
    )
    assert log_workout.invoke(
        {
            "user_id": "asha",
            "entries": [
                {"exercise": "Wall Sit", "sets": 3, "amount": "30 seconds"},
                {"exercise": "Glute Bridge", "sets": 3, "amount": "15 reps"},
            ],
        }
    ) == (
        "Not logged: Wall Sit load the knee, and Asha has a knee injury. "
        "Nothing was saved. Suggest a safe exercise from the library instead."
    )


class TinyState(TypedDict):
    result: str


def tiny_graph():
    def call_tool(state):
        return {"result": log_workout.invoke({"user_id": "asha", "entries": GOOD})}

    graph = StateGraph(TinyState)
    graph.add_node("call_tool", call_tool)
    graph.add_edge(START, "call_tool")
    graph.add_edge("call_tool", END)
    return graph.compile(checkpointer=InMemorySaver())


@pytest.mark.parametrize(
    ("answer", "saved"),
    [("yes", True), ("Yes.", True), ("y", True), ("no", False), ("later", False)],
)
def test_log_workout_pauses_and_saves_only_on_yes(tmp_path, monkeypatch, answer, saved):
    log_path = tmp_path / "logs" / "workouts.jsonl"
    monkeypatch.setattr(tools_module, "LOG_PATH", log_path)
    today = datetime.now().date().isoformat()
    graph = tiny_graph()
    config = {"configurable": {"thread_id": "t1"}}

    paused = graph.invoke({"result": ""}, config=config)
    assert paused["__interrupt__"][0].value == {
        "question": f"Log 1 exercises for Asha on {today}? (yes/no)",
        "lines": ["Glute Bridge: 3 x 15 reps"],
    }
    done = graph.invoke(Command(resume=answer), config=config)

    if saved:
        assert done["result"] == f"Logged 1 exercises for Asha on {today}."
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        assert records == [
            {
                "user_id": "asha",
                "date": today,
                "entries": [{"exercise": "Glute Bridge", "sets": 3, "amount": "15 reps"}],
            }
        ]
    else:
        assert done["result"] == "Not logged. Asha chose not to save this workout."
        assert not log_path.exists()
