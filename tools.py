from ingest import load_store, load_exercises
from langchain_core.tools import tool
from typing import Literal, Optional

store = load_store()

exercises = load_exercises()

RELATED_MUSCLE_GROUPS = {
    "legs": ["legs", "glutes", "hamstrings"],
    "back": ["back", "upper back"],
}

@tool
def search_exercises(query: str, equipment: Literal['none', 'dumbbells', 'band'], muscle_group: Optional[Literal['legs','glutes','hamstrings','chest','back', 'upper back', 'shoulders','arms','core']] = None) ->str :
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

    muscle_groups = RELATED_MUSCLE_GROUPS.get(muscle_group,[muscle_group])
    FALLBACK_STRING = f"No exercises found for equipment: {equipment}, muscle group: {', '.join(muscle_groups)}." if muscle_group else f"No exercises found for equipment: {equipment}."
    if muscle_group:
        filter = {"$and": [
            {"muscle_group": {"$in" : muscle_groups}},
            {"equipment": equipment}

        ]}
    else:
        filter = {"equipment":equipment}
    docs = store.similarity_search(query, k=4, filter=filter)
    if docs:
        for doc in docs:
            lines.append(f"{doc.metadata['name']} | {doc.metadata['muscle_group']} | {doc.metadata['equipment']} | {doc.metadata['level']} | joints: {doc.metadata['joints_loaded']} | {doc.metadata['prescription']}")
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
        if name in exercise.metadata['name'].lower():
            matches.append(exercise)
    if len(matches) == 1:
        match = matches[0]
        lines = match.page_content.splitlines()
        text = '\n'.join(lines[1:])
        return f"{lines[0]}\njoints: {match.metadata['joints_loaded']} | {match.metadata['prescription']}\n\n{text}"
    elif len(matches) > 1:
        titles = [exercise.metadata['name'] for exercise in matches]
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

tools = [search_exercises, get_exercise, calculate]

if __name__ == "__main__":
    import sys

    print("--- free checks ---")
    print(get_exercise.invoke({"name": "goblet squat"})[:120], "...")
    print("ok  " if "knee" in get_exercise.invoke({"name": "goblet squat"}) else "FAIL", "goblet squat shows joints")
    many = get_exercise.invoke({"name": "curl"})
    print("ok  " if "Band Bicep Curl" in many and "Hammer Curl" in many else "FAIL", "'curl' lists the matches:", many[:100])
    print("ok  " if "not" in get_exercise.invoke({"name": "deadlift machine"}).lower() else "FAIL", "unknown name")
    print("ok  " if calculate.invoke({"expression": "3 * 12"}).strip() == "36" else "FAIL", "3 * 12 = 36")
    print("ok  " if "import" not in calculate.invoke({"expression": "__import__('os')"}) or "not" in calculate.invoke({"expression": "__import__('os')"}).lower() else "FAIL",
          "refuses code:", calculate.invoke({"expression": "__import__('os')"}))
    print("tools:", [t.name for t in tools])

    if len(sys.argv) > 1 and sys.argv[1] == "run":
        print("\n--- search (embedding calls only) ---")
        for args in [
            {"query": "leg exercise", "equipment": "dumbbells", "muscle_group": "legs"},
            {"query": "leg exercise", "equipment": "none",      "muscle_group": "legs"},
            {"query": "back exercise", "equipment": "band",     "muscle_group": "back"},
            {"query": "anything",      "equipment": "band",     "muscle_group": "legs"},
            {"query": "glute exercise","equipment": "none",     "muscle_group": "glutes"},
        ]:
            print(f"\n{args['muscle_group']} + {args['equipment']}:")
            print(search_exercises.invoke(args))