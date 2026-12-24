import tempfile
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command

from fitbuddy.agents import tools
from fitbuddy.graph.chat_graph import workflow
from fitbuddy.graph.storage import config_for

tools.LOG_PATH = Path(tempfile.mkdtemp()) / "logs" / "workouts.jsonl"

config = {**config_for(f"test-log-{uuid4().hex[:6]}"),
          "run_name": "fitbuddy-log-test", "tags": ["fitbuddy", "test", "log"]}

turns = [
    ("give me a 2-exercise leg workout", None),
    ("log that workout",                 "yes"),
    ("give me a quick core workout",     None),
    ("log it",                           "no"),
    ("log a workout of Band Lateral Raise 3x12", "yes"),
]

for message, answer in turns:
    print(f"\nyou> {message}")
    result = workflow.invoke({"messages": [message], "user_id": "asha", "guard_retries": 0}, config=config)
    paused = False
    while result.get("__interrupt__"):
        paused = True
        payload = result["__interrupt__"][0].value
        print(payload["question"])
        for line in payload["lines"]:
            print(f"  {line}")
        print(f"yes/no> {answer}")
        result = workflow.invoke(Command(resume=answer or "no"), config=config)
    print(f"bot> {result['messages'][-1].content}")
    lines = tools.LOG_PATH.read_text(encoding="utf-8").splitlines() if tools.LOG_PATH.exists() else []
    print(f"   [paused: {paused} | log lines so far: {len(lines)}]")

print("\nreal log untouched:", not Path("logs/workouts.jsonl").exists())
