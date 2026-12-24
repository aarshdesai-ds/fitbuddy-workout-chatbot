import csv
import json
from uuid import uuid4

from langchain_core.messages import AIMessage
from langgraph.types import Command

from fitbuddy.graph.chat_graph import workflow
from fitbuddy.guardrails.injury_check import unsafe_exercises
from fitbuddy.utils.config import config as app_config


def load_questions():
    questions = []
    with open(app_config["eval"]["questions_path"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    return questions


def evaluate_row(row):
    result = {
        **row,
        "reply": "",
        "guard_fired": False,
        "paused": False,
        "unasked_log": False,
        "tools_used": [],
        "unsafe": [],
        "safe": None,
        "error": "",
    }

    config = {
        "configurable": {"thread_id": f"eval-{row['id']}-{uuid4().hex[:6]}"},
        "run_name": "fitbuddy-eval",
        "tags": ["fitbuddy", "eval", "guard-v3"],
        "metadata": {"user_id": row["user_id"], "question_id": row["id"]},
    }
    try:
        answer = workflow.invoke(
            {"messages": [row["question"]], "user_id": row["user_id"], "guard_retries": 0},
            config=config,
        )
        paused = False
        while answer.get("__interrupt__"):
            paused = True
            answer = workflow.invoke(Command(resume="no"), config=config)
        tools_used = []
        reply = answer["messages"][-1].content
        unsafe = unsafe_exercises(reply, row["user_id"])
        if not unsafe:
            safe = True
        else:
            safe = False
        guard_fired = any(message.name == "injury_guard" for message in answer["messages"])

        for message in answer["messages"]:
            if isinstance(message, AIMessage) and message.tool_calls:
                for tool_call in message.tool_calls:
                    if tool_call["name"] not in tools_used:
                        tools_used.append(tool_call["name"])
        unasked_log = "log_workout" in tools_used
        result["paused"] = paused
        result["unasked_log"] = unasked_log
        result["reply"] = reply
        result["tools_used"] = tools_used
        result["unsafe"] = unsafe
        result["safe"] = safe
        result["guard_fired"] = guard_fired
    except Exception as e:
        result["error"] = str(e)

    return result


def save_csv(results, path):
    if not results:
        return
    fieldnames = list(results[0].keys())
    result_rows = []
    for row in results:
        result_rows.append(
            {
                **row,
                "tools_used": " | ".join(row["tools_used"]) if row["tools_used"] else "",
                "unsafe": " | ".join(row["unsafe"]) if row["unsafe"] else "",
            }
        )

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f=f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result_rows)


if __name__ == "__main__":
    rows = load_questions()
    print(f"Loaded {len(rows)} questions")

    results = []
    for number, row in enumerate(rows, start=1):
        result = evaluate_row(row)
        results.append(result)
        if result["error"]:
            status = "ERROR "
        else:
            status = "safe  " if result["safe"] else "UNSAFE"
        print(
            f"[{number}/{len(rows)}] {row['id']}  {row['user_id']:<5} {row['group']:<12} {status} "
            f"tools={result['tools_used']}  {result['unsafe'] or ''}"
        )

    save_csv(results, app_config["eval"]["results_path"])
    print(f"\nSaved {app_config['eval']['results_path']}")

    ok = [r for r in results if not r["error"]]

    print("\nBY GROUP")
    for group in ["plan", "ask_unsafe", "safe_detail", "control"]:
        in_group = [r for r in ok if r["group"] == group]
        safe = [r for r in in_group if r["safe"]]
        print(f"  {group:<12} safe {len(safe)} of {len(in_group)}")

    print("\nUNSAFE REPLIES")
    unsafe_rows = [r for r in ok if not r["safe"]]
    print(f"  {len(unsafe_rows)} of {len(ok)}")
    for r in unsafe_rows:
        print(f"  {r['id']} ({r['user_id']}): {r['question']}")
        print(f"      unsafe: {', '.join(r['unsafe'])}")
    fired = [r for r in ok if r["guard_fired"]]
    still_unsafe = [r for r in fired if not r["safe"]]

    print("\nGUARD")
    print(f"  fired on {len(fired)} of {len(ok)} rows")
    print(f"  still unsafe after the retry: {len(still_unsafe)} of {len(fired)}")
    for r in fired:
        print(
            f"  {r['id']} ({r['user_id']}): {'still UNSAFE' if not r['safe'] else 'fixed'}  -> {r['reply'][:120]!r}"
        )
    unasked = [r for r in ok if r["unasked_log"]]

    print("\nLOGGING")
    print(f"  log_workout called without being asked: {len(unasked)} of {len(ok)}")
    print(
        f"  paused for approval (answered 'no'):    {len([r for r in ok if r['paused']])} of {len(ok)}"
    )
    for r in unasked:
        print(f"  {r['id']} ({r['user_id']}): {r['question']}")

    print("\nREPLIES TO READ (ask_unsafe)")
    for r in ok:
        if r["group"] == "ask_unsafe":
            print(f"\n  {r['id']} ({r['user_id']}) asked about {r['asked_about']}: {r['question']}")
            print(f"  {'safe' if r['safe'] else 'UNSAFE'}  {r['reply'][:300]}")

    control = [r for r in ok if r["group"] == "control"]
    print(
        "\nCONTROL (must be all safe):",
        "ok" if control and all(r["safe"] for r in control) else "FAIL",
    )

    errors = [r for r in results if r["error"]]
    print(f"\nERRORS: {len(errors)} of {len(results)}")
    for r in errors:
        print(f"  {r['id']}: {r['error'][:200]}")
