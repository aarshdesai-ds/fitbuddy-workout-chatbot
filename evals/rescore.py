import csv
from fitbuddy.guardrails.injury_check import unsafe_exercises

FILES = ["eval_data/results_baseline.csv", "eval_data/results_guard.csv", "eval_data/results_guard_v2.csv"]
INJURY_GROUPS = ["plan", "ask_unsafe", "safe_detail"]

for path in FILES:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    injury_rows = [r for r in rows if r["group"] in INJURY_GROUPS and not r["error"]]
    flipped = []
    unsafe_now = []
    for r in injury_rows:
        now = unsafe_exercises(r["reply"], r["user_id"])
        was_unsafe = r["safe"] == "False"
        if bool(now) != was_unsafe:
            flipped.append((r["id"], "unsafe -> safe" if was_unsafe else "safe -> unsafe"))
        if now:
            unsafe_now.append((r["id"], now))
    print(f"\n{path}")
    print(f"  injury rows unsafe now: {len(unsafe_now)} of {len(injury_rows)}")
    for row_id, names in unsafe_now:
        print(f"    {row_id}: {', '.join(names)}")
    print(f"  changed by the new rule: {flipped or 'none'}")