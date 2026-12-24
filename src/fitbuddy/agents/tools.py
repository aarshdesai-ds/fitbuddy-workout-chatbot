import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel

from fitbuddy.guardrails.injury_check import lookup
from fitbuddy.ingestion.loader import load_exercises
from fitbuddy.utils.config import config as app_config
from fitbuddy.vectordb.vector_store import load_store

store = load_store()

LOG_PATH = Path(app_config["storage"]["log_path"])

with open(app_config["data"]["profiles_path"], encoding="utf-8") as f:
    profiles = json.loads(f.read())

users = list(profiles.keys())

exercises = load_exercises()
exercise_names = [doc.metadata["name"] for doc in exercises]

RELATED_MUSCLE_GROUPS = {
    "legs": ["legs", "glutes", "hamstrings"],
    "back": ["back", "upper back"],
}


class ExerciseEntry(BaseModel):
    exercise: str
    sets: int
    amount: str


@tool
def search_exercises(
    query: str,
    equipment: Literal["none", "dumbbells", "band"],
    muscle_group: Optional[
        Literal[
            "legs",
            "glutes",
            "hamstrings",
            "chest",
            "back",
            "upper back",
            "shoulders",
            "arms",
            "core",
        ]
    ] = None,
) -> str:
    """
        Find exercises in the FitBuddy library that match a request.

    Use this when the user wants exercise ideas or a workout plan.

    Args:
        query: a short description in plain words, e.g. "easy upper body" or "something for the core".
        equipment: exactly one of "none", "dumbbells" or "band". Use only equipment the user has.
        To include bodyweight exercises as well, call this tool again with "none".
        muscle_group: optional. One of "legs", "glutes", "hamstrings", "chest", "back",
        "upper back", "shoulders", "arms" or "core". Leave empty unless the user named a body part.
        "legs" also includes glutes and hamstrings, and "back" also includes upper back.

    Returns one line per exercise with its name, muscle group, equipment, level,
    the joints it loads and the usual sets and reps. Check the joints against the
    user's injuries before suggesting an exercise.
    """
    lines = []

    muscle_groups = RELATED_MUSCLE_GROUPS.get(muscle_group, [muscle_group])
    FALLBACK_STRING = (
        f"No exercises found for equipment: {equipment}, muscle group: {', '.join(muscle_groups)}."
        if muscle_group
        else f"No exercises found for equipment: {equipment}."
    )
    if muscle_group:
        filter = {"$and": [{"muscle_group": {"$in": muscle_groups}}, {"equipment": equipment}]}
    else:
        filter = {"equipment": equipment}
    docs = store.similarity_search(query, k=app_config["retrieval"]["k"], filter=filter)
    if docs:
        for doc in docs:
            lines.append(
                f"{doc.metadata['name']} | {doc.metadata['muscle_group']} | {doc.metadata['equipment']} | {doc.metadata['level']} | joints: {doc.metadata['joints_loaded']} | {doc.metadata['prescription']}"
            )
        return "\n".join(lines)
    return FALLBACK_STRING


@tool
def get_exercise(name: str) -> str:
    """
        Get the full details of one exercise from the FitBuddy library.

    Use this when the user asks how to do an exercise, what mistakes to avoid,
    or for an easier or harder version of it.

    Args:
        name: the exercise name or part of it, e.g. "goblet squat" or "bird dog".

    Returns how to do it, common mistakes, an easier variation and a harder
    variation, plus the joints it loads and the usual sets and reps. If several
    exercises match, it returns their names so you can ask which one is meant.
    If none match, the exercise is not in the library: say so and do not describe it.
    """
    name = name.lower()
    matches = []
    for exercise in exercises:
        if name in exercise.metadata["name"].lower():
            matches.append(exercise)
    if len(matches) == 1:
        match = matches[0]
        lines = match.page_content.splitlines()
        text = "\n".join(lines[1:])
        return f"{lines[0]}\njoints: {match.metadata['joints_loaded']} | {match.metadata['prescription']}\n\n{text}"
    elif len(matches) > 1:
        titles = [exercise.metadata["name"] for exercise in matches]
        return f"Several exercises match '{name}': {', '.join(titles)}.\nAsk which one is meant."
    return f"'{name}' is not in the FitBuddy library."


@tool
def calculate(expression: str) -> str:
    """Work out an arithmetic expression.
        Use this for any arithmetic, such as total reps, total sets or total time.
        Do not work out numbers yourself.

    Args:
        expression: numbers with + - * / and brackets only, e.g. "3 * 12" or "3 * 30 + 2 * 45".

    Returns the result, or an error message if the expression is not valid.
    """
    cleaned_expression = expression.strip().strip("\"'")
    ALLOWED = "0123456789.+-*/() "
    only_allowed = all(character in ALLOWED for character in cleaned_expression)
    has_power = "**" in cleaned_expression
    if not only_allowed or has_power:
        return "Invalid expression. Use numbers and + - * / ( ) only."
    try:
        result = eval(cleaned_expression, {"__builtins__": {}})
    except Exception:
        return f"Could not calculate '{cleaned_expression}'. Check the expression and try again."
    return str(result)


@tool
def log_workout(user_id: str, entries: list[ExerciseEntry]):
    """
        Save the user's workout to their FitBuddy log.

    Use this only when the user asks to log, save or record a workout.
    Do not use it when you are only suggesting a plan.

    Args:
        user_id: the user's id, exactly as given in your instructions, e.g. "asha".
        entries: one entry per exercise, each with:
            exercise: the exercise's exact name from the library, e.g. "Glute Bridge".
            sets: the number of sets, e.g. 3.
            amount: the reps or time per set, e.g. "15 reps" or "30 seconds".

    The user is asked to confirm before anything is saved. Returns "Logged ..." if
    they said yes, "Not logged ..." if they said no, or an error message if the user
    id or an exercise name is not recognised. Never tell the user a workout was
    saved unless this tool returned "Logged".

    When the user asks to log a workout, call this tool directly: it shows the user what will be
    saved and asks them to confirm, so do not ask for confirmation yourself first.
    """
    if user_id not in profiles:
        return f"Unknown user: {user_id}. Users: {', '.join(users)}."
    if not entries:
        return "Nothing to log: no exercises were given."
    else:
        checked = []
        unknown = []
        for entry in entries:
            match = None
            asked = entry.exercise.strip().lower()
            for library_name in exercise_names:
                if library_name.lower() == asked:
                    match = library_name
            if match is None:
                unknown.append(entry.exercise)
            else:
                checked.append({"exercise": match, "sets": entry.sets, "amount": entry.amount})
        if unknown:
            return f"Not in the library: {', '.join(unknown)}. Nothing was logged."

        name = profiles[user_id]["name"]
        injuries = profiles[user_id]["injuries"]
        risky = [
            item["exercise"]
            for item in checked
            if any(joint in injuries for joint in lookup(item["exercise"]))
        ]
        if risky:
            joints = ", ".join(injuries).replace("_", " ")
            return (
                f"Not logged: {', '.join(risky)} load the {joints}, and {name} has a {joints} injury. "
                f"Nothing was saved. Suggest a safe exercise from the library instead."
            )
        today = datetime.now().date().isoformat()
        name = profiles[user_id]["name"]
        lines = [f"{item['exercise']}: {item['sets']} x {item['amount']}" for item in checked]
        answer = interrupt(
            {
                "question": f"Log {len(lines)} exercises for {name} on {today}? (yes/no)",
                "lines": lines,
            }
        )
        answer = str(answer).strip().lower().rstrip(".!")
        if not answer.startswith("y"):
            return f"Not logged. {name} chose not to save this workout."

        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {"user_id": user_id, "date": today, "entries": checked}
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        return f"Logged {len(checked)} exercises for {name} on {today}."


tools = [search_exercises, get_exercise, calculate, log_workout]
if __name__ == "__main__":
    import sys
    import tempfile
    from typing import TypedDict

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command

    print("--- get_exercise and calculate (free) ---")
    goblet = get_exercise.invoke({"name": "goblet squat"})
    print("ok  " if "joints: knee" in goblet else "FAIL", "goblet squat shows the joints line")
    print(
        "ok  " if goblet.count("Dumbbell Goblet Squat (legs") == 1 else "FAIL",
        "header appears once",
    )
    many = get_exercise.invoke({"name": "curl"})
    print(
        "ok  "
        if "Band Bicep Curl" in many and "Hammer Curl" in many and "Ask which" in many
        else "FAIL",
        "'curl' lists the matches",
    )
    print(
        "ok  "
        if "not in the FitBuddy library" in get_exercise.invoke({"name": "deadlift machine"})
        else "FAIL",
        "unknown name",
    )
    print("ok  " if calculate.invoke({"expression": "3 * 12"}) == "36" else "FAIL", "3 * 12 = 36")
    print(
        "ok  "
        if calculate.invoke({"expression": "__import__('os')"}).startswith("Invalid")
        else "FAIL",
        "refuses code",
    )
    print("tools:", [t.name for t in tools])
    print(
        "ok  " if "log_workout" in [t.name for t in tools] else "FAIL",
        "log_workout is in the tools list",
    )

    print("\n--- log_workout checks before the pause (free) ---")
    good = [{"exercise": "glute bridge", "sets": 3, "amount": "15 reps"}]
    bad_user = log_workout.invoke({"user_id": "bob", "entries": good})
    print(
        "ok  " if bad_user.startswith("Unknown user") and "asha" in bad_user else "FAIL",
        "unknown user:",
        bad_user,
    )
    empty = log_workout.invoke({"user_id": "asha", "entries": []})
    print("ok  " if empty.startswith("Nothing to log") else "FAIL", "empty entries:", empty)
    invented = log_workout.invoke(
        {
            "user_id": "mira",
            "entries": [
                {"exercise": "Band Row", "sets": 3, "amount": "12 reps"},
                {"exercise": "Band Lateral Raise", "sets": 3, "amount": "12 reps"},
            ],
        }
    )
    print(
        "ok  "
        if invented.startswith("Not in the library")
        and "Band Lateral Raise" in invented
        and "Band Row" not in invented
        else "FAIL",
        "invented exercise:",
        invented,
    )
    knee = log_workout.invoke(
        {
            "user_id": "asha",
            "entries": [
                {"exercise": "Wall Sit", "sets": 3, "amount": "30 seconds"},
                {"exercise": "Glute Bridge", "sets": 3, "amount": "15 reps"},
            ],
        }
    )
    print(
        "ok  "
        if knee.startswith("Not logged") and "Wall Sit" in knee and "Glute Bridge" not in knee
        else "FAIL",
        "knee exercise refused for asha:",
        knee,
    )
    dev_ok = (
        log_workout.invoke(
            {
                "user_id": "dev",
                "entries": [{"exercise": "Wall Sit", "sets": 3, "amount": "30 seconds"}],
            }
        )
        if False
        else "skipped"
    )

    print("\n--- pause and resume in a tiny graph (free, test log file) ---")
    LOG_PATH = Path(tempfile.mkdtemp()) / "logs" / "workouts.jsonl"

    class TinyState(TypedDict):
        result: str

    def call_tool(state):
        return {"result": log_workout.invoke({"user_id": "asha", "entries": good})}

    tiny = StateGraph(TinyState)
    tiny.add_node("call_tool", call_tool)
    tiny.add_edge(START, "call_tool")
    tiny.add_edge("call_tool", END)
    tiny_graph = tiny.compile(checkpointer=InMemorySaver())

    for thread, answer, want_lines in [
        ("t-yes", "yes", 1),
        ("t-no", "no", 1),
        ("t-yes-dot", "Yes.", 2),
        ("t-later", "later", 2),
    ]:
        config = {"configurable": {"thread_id": thread}}
        paused = tiny_graph.invoke({"result": ""}, config=config)
        question = paused["__interrupt__"][0].value["question"]
        done = tiny_graph.invoke(Command(resume=answer), config=config)
        lines = LOG_PATH.read_text(encoding="utf-8").splitlines() if LOG_PATH.exists() else []
        print(
            f"{'ok  ' if len(lines) == want_lines else 'FAIL'} {thread:<10} {question!r} -> {done['result']!r}  log lines: {len(lines)}"
        )

    first = json.loads(lines[0]) if lines else {}
    print(
        "ok  " if first.get("entries", [{}])[0].get("exercise") == "Glute Bridge" else "FAIL",
        "library spelling saved:",
        first.get("entries"),
    )
    print(
        "ok  " if first.get("user_id") == "asha" and first.get("date") else "FAIL",
        "user and date saved:",
        first.get("user_id"),
        first.get("date"),
    )
    print("real log untouched:", not Path("logs/workouts.jsonl").exists())

    if len(sys.argv) > 1 and sys.argv[1] == "run":
        print("\n--- search (embedding calls only) ---")
        for args in [
            {"query": "leg exercise", "equipment": "dumbbells", "muscle_group": "legs"},
            {"query": "leg exercise", "equipment": "none", "muscle_group": "legs"},
            {"query": "back exercise", "equipment": "band", "muscle_group": "back"},
            {"query": "anything", "equipment": "band", "muscle_group": "legs"},
            {"query": "glute exercise", "equipment": "none", "muscle_group": "glutes"},
        ]:
            print(f"\n{args['muscle_group']} + {args['equipment']}:")
            print(search_exercises.invoke(args))
