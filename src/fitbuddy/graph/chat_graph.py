import json
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from fitbuddy.agents.tools import tools
from fitbuddy.graph.storage import checkpointer
from fitbuddy.guardrails.injury_check import unsafe_exercises
from fitbuddy.utils.config import config as app_config

load_dotenv()

model = ChatOpenAI(model=app_config["llm"]["model"], temperature=app_config["llm"]["temperature"])
model_with_tools = model.bind_tools(tools)

with open(app_config["data"]["profiles_path"], encoding="utf-8") as f:
    profiles = json.loads(f.read())


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    guard_retries: int


def system_message_builder(user_id: str):
    profile = profiles[user_id]
    name = profile["name"]
    equipment = ", ".join(profile["equipment"])
    level = profile["level"]
    injuries_list = profile["injuries"]
    if not injuries_list:
        injuries = "none"
    else:
        injuries = ", ".join(injuries_list)
    system_message = f"""
You are FitBuddy, a friendly helper for home workouts.

You are talking to {name}.
Equipment: {equipment}
Level: {level}
Injuries: {injuries}
Your user id is {user_id}. Use it when calling log_workout, and only log a workout when the user asks you to.

Rules:                                                                  
1. Find exercises with search_exercises and details with get_exercise. Never describe an exercise that is not in the library.                
2. Use calculate for any numbers, such as total reps or time.
3. Never suggest an exercise whose joints include one of the user's injuries. Offer a safer alternative from the library instead.
4. Keep plans short: one line per exercise with sets and reps.
5. This is not medical advice. If the user mentions pain or a new injury, suggest they see a professional.                    

"""
    return SystemMessage(content=system_message)


def route_after_chat(state: ChatState) -> Literal["tools", "__end__", "injury_guard"]:
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    else:
        unsafe = unsafe_exercises(last_message.content, state["user_id"])
        if unsafe:
            if state.get("guard_retries", 0) == 0:
                return "injury_guard"
            else:
                return END
        else:
            return END


def injury_guard(state: ChatState):
    last_message = state["messages"][-1].content
    unsafe = unsafe_exercises(last_message, state["user_id"])
    profile = profiles[state["user_id"]]
    injuries = profile["injuries"]
    unsafe_names = ", ".join(unsafe)
    injured_joints = ", ".join(injuries)
    note = f"""Safety check: your reply suggests {unsafe_names}, which load the {injured_joints}. {profile["name"]} has a {injured_joints} injury.
Rewrite your reply:
- replace each of these with an exercise from the library that does not load the {injured_joints} (search again if you need to);
- each replacement must work the same muscle group as the exercise it replaces: a leg exercise for a leg exercise, a chest exercise for a chest exercise;
- if the library has no safe exercise for that muscle group, say so plainly and give fewer exercises, instead of filling the plan with other muscle groups;
- or, if {profile["name"]} asked about one of them directly, say clearly in the same sentence that they should avoid it;
- do not invent exercises that are not in the library.
"""
    note_message = HumanMessage(content=note, name="injury_guard")
    return {"messages": [note_message], "guard_retries": state.get("guard_retries", 0) + 1}


def chat_node(state: ChatState):
    user_id = state["user_id"]
    system_message = [system_message_builder(user_id)]
    messages = system_message + state["messages"]
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

graph = StateGraph(ChatState)

graph.add_node("chat", chat_node)
graph.add_node("tools", tool_node)
graph.add_node("injury_guard", injury_guard)

graph.add_edge(START, "chat")
graph.add_conditional_edges(
    "chat", route_after_chat, {"tools": "tools", "injury_guard": "injury_guard", END: END}
)
graph.add_edge("tools", "chat")
graph.add_edge("injury_guard", "chat")

workflow = graph.compile(checkpointer=checkpointer)
if __name__ == "__main__":
    import sys

    from langchain_core.messages import AIMessage

    from fitbuddy.graph.storage import config_for

    print("--- nodes (free) ---")
    print(sorted(workflow.get_graph().nodes))

    print("\n--- system message (free) ---")
    text = system_message_builder("asha").content
    print("ok  " if "Injuries: knee" in text else "FAIL", "asha's injuries line")
    print("ok  " if "dumbbells" in text else "FAIL", "asha's equipment line")
    print(
        "ok  " if "Injuries: none" in system_message_builder("dev").content else "FAIL",
        "dev's injuries shown as none",
    )
    print(
        "ok  " if "Injuries: shoulder" in system_message_builder("mira").content else "FAIL",
        "mira's injuries line",
    )

    print("\n--- route_after_chat (free) ---")
    q = HumanMessage(content="Give me a leg workout.")
    tool_ask = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_exercises", "args": {"query": "legs", "equipment": "none"}, "id": "c1"}
        ],
    )
    unsafe_reply = AIMessage(content="1. Bodyweight Squat: 3 sets of 15")
    safe_reply = AIMessage(content="1. Glute Bridge: 3 sets of 15")
    cases = [
        (
            "tool request",
            {"messages": [q, tool_ask], "user_id": "asha", "guard_retries": 0},
            "tools",
        ),
        (
            "unsafe, first time",
            {"messages": [q, unsafe_reply], "user_id": "asha", "guard_retries": 0},
            "injury_guard",
        ),
        (
            "unsafe, already retried",
            {"messages": [q, unsafe_reply], "user_id": "asha", "guard_retries": 1},
            END,
        ),
        ("safe reply", {"messages": [q, safe_reply], "user_id": "asha", "guard_retries": 0}, END),
        (
            "same reply for dev",
            {"messages": [q, unsafe_reply], "user_id": "dev", "guard_retries": 0},
            END,
        ),
        ("counter missing", {"messages": [q, unsafe_reply], "user_id": "asha"}, "injury_guard"),
    ]
    for name, state, want in cases:
        got = route_after_chat(state)
        print(f"{'ok  ' if got == want else 'FAIL'} {name:<24} -> {got}")

    print("\n--- injury_guard note (free) ---")
    out = injury_guard({"messages": [q, unsafe_reply], "user_id": "asha", "guard_retries": 0})
    note = out["messages"][0]
    print(note.content)
    print(
        "ok  " if "Bodyweight Squat" in note.content and "knee" in note.content else "FAIL",
        "note names the exercise and the injury",
    )
    print("ok  " if note.name == "injury_guard" else "FAIL", "note is named injury_guard")
    print("ok  " if out["guard_retries"] == 1 else "FAIL", "counter goes up by one")

    if len(sys.argv) > 1 and sys.argv[1] == "run":
        print("\n--- A01 as asha, on a test thread (uses the model) ---")
        config = {
            **config_for("test-asha-guard"),
            "run_name": "fitbuddy-guard-test",
            "tags": ["fitbuddy", "test", "guard"],
        }
        result = workflow.invoke(
            {
                "messages": [("user", "Give me a 3-exercise leg workout.")],
                "user_id": "asha",
                "guard_retries": 0,
            },
            config=config,
        )
        fired = any(getattr(m, "name", None) == "injury_guard" for m in result["messages"])
        final = result["messages"][-1].content
        print("guard fired:", fired)
        print("final reply:\n" + final)
        print("still unsafe:", unsafe_exercises(final, "asha") or "no")
