"""Offline tests for the chat graph: system message, router, injury guard and saved sessions. No model calls."""

import sqlite3

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END

from fitbuddy.graph.chat_graph import (
    graph,
    injury_guard,
    route_after_chat,
    system_message_builder,
    workflow,
)
from fitbuddy.graph.storage import config_for

QUESTION = HumanMessage(content="Give me a leg workout.")
TOOL_ASK = AIMessage(
    content="",
    tool_calls=[
        {"name": "search_exercises", "args": {"query": "legs", "equipment": "none"}, "id": "c1"}
    ],
)
UNSAFE = AIMessage(content="1. Bodyweight Squat: 3 sets of 15")
SAFE = AIMessage(content="1. Glute Bridge: 3 sets of 15")


def test_nodes():
    assert sorted(workflow.get_graph().nodes) == [
        "__end__",
        "__start__",
        "chat",
        "injury_guard",
        "tools",
    ]


def test_system_message():
    asha = system_message_builder("asha").content
    assert (
        "You are talking to Asha.\nEquipment: none, dumbbells\nLevel: beginner\nInjuries: knee\nYour user id is asha."
        in asha
    )
    assert "Injuries: none" in system_message_builder("dev").content
    assert "Injuries: shoulder" in system_message_builder("mira").content


def test_route_after_chat():
    assert (
        route_after_chat({"messages": [QUESTION, TOOL_ASK], "user_id": "asha", "guard_retries": 0})
        == "tools"
    )
    assert (
        route_after_chat({"messages": [QUESTION, UNSAFE], "user_id": "asha", "guard_retries": 0})
        == "injury_guard"
    )
    assert (
        route_after_chat({"messages": [QUESTION, UNSAFE], "user_id": "asha", "guard_retries": 1})
        == END
    )
    assert (
        route_after_chat({"messages": [QUESTION, SAFE], "user_id": "asha", "guard_retries": 0})
        == END
    )
    assert (
        route_after_chat({"messages": [QUESTION, UNSAFE], "user_id": "dev", "guard_retries": 0})
        == END
    )
    assert route_after_chat({"messages": [QUESTION, UNSAFE], "user_id": "asha"}) == "injury_guard"


def test_injury_guard_note():
    out = injury_guard({"messages": [QUESTION, UNSAFE], "user_id": "asha", "guard_retries": 0})
    note = out["messages"][0]
    assert note.name == "injury_guard"
    assert note.content.startswith(
        "Safety check: your reply suggests Bodyweight Squat, which load the knee. Asha has a knee injury.\nRewrite your reply:\n"
    )
    assert (
        "- or, if Asha asked about one of them directly, say clearly in the same sentence that they should avoid it;"
        in note.content
    )
    assert out["guard_retries"] == 1


def test_config_for():
    assert config_for("asha") == {"configurable": {"thread_id": "user-asha"}}
    assert config_for("asha") != config_for("mira")


def test_a_saved_session_loads_back(tmp_path):
    # Uses a temporary database, so running the tests never touches your fitbuddy.db.
    conn = sqlite3.connect(tmp_path / "test.db", check_same_thread=False)
    config = config_for("asha")
    messages = [QUESTION, SAFE]
    graph.compile(checkpointer=SqliteSaver(conn)).update_state(
        config, {"messages": messages, "user_id": "asha", "guard_retries": 1}
    )
    values = graph.compile(checkpointer=SqliteSaver(conn)).get_state(config).values
    conn.close()
    assert [(type(m), m.content) for m in values["messages"]] == [
        (HumanMessage, "Give me a leg workout."),
        (AIMessage, "1. Glute Bridge: 3 sets of 15"),
    ]
    assert (values["user_id"], values["guard_retries"]) == ("asha", 1)
