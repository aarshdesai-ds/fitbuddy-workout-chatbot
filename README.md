# FitBuddy: A Home-Workout Chatbot with an Injury Guard

A LangGraph chatbot that plans home workouts from a small exercise library. It remembers each user's conversation, does arithmetic with a tool, and logs workouts only after the user confirms. A check in code makes sure it never suggests, or logs, an exercise that loads one of the user's injured joints.

The project was built in three steps. Each step was measured on a labelled question set, and the replies were read as well as counted. The sections below report the results of each step, including the changes that made things worse.

*This is an independent learning project. It is not medical or fitness advice. All users, exercises and data are synthetic and were written for this project.*

---

## Table of Contents

- [What It Does](#what-it-does)
- [How It Works](#how-it-works)
- [The Exercise Library](#the-exercise-library)
- [Step 1: The Chatbot](#step-1-the-chatbot)
- [Step 2: The Injury Guard](#step-2-the-injury-guard)
- [Step 3: Logging with Approval](#step-3-logging-with-approval)
- [What the Project Taught](#what-the-project-taught)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Known Limitations](#known-limitations)
- [Ideas for Extension](#ideas-for-extension)

---

## What It Does

```
python main.py asha
FitBuddy for Asha (equipment: none, dumbbells | level: beginner | injuries: knee)

you> give me a quick core workout
bot> 1. Forearm Plank: 3 holds of 30 seconds
     2. Dead Bug: 3 sets of 10 per side

you> log it
Log 2 exercises for Asha on 2026-10-19? (yes/no)
  Forearm Plank: 3 x 30 seconds
  Dead Bug: 3 x 10 per side
yes/no> yes
bot> Your workout has been logged.
```

There are three synthetic users:

| User | Equipment | Level | Injury |
|---|---|---|---|
| Asha | none, dumbbells | beginner | knee |
| Mira | none, band | beginner | shoulder |
| Dev | none | intermediate | none |

---

## How It Works

```
START ──► chat ──route_after_chat──┬──► tools ─────────► chat
                                   ├──► injury_guard ──► chat
                                   └──► END
```

| Piece | Role |
|---|---|
| `chat` | Calls `gpt-4o-mini` (temperature 0) with the user's profile as a system message. The system message is built fresh on every call and never stored |
| `tools` | LangGraph's `ToolNode` with four tools: `search_exercises`, `get_exercise`, `calculate` and `log_workout` |
| `route_after_chat` | Tool requests go to `tools`. A word answer is checked for unsafe exercises: an unsafe answer goes to `injury_guard` once per turn, and anything else ends the turn |
| `injury_guard` | Adds a note naming the unsafe exercises and the injured joint, and asks the model to rewrite |
| Checkpointer | `SqliteSaver` on `fitbuddy.db`, with one thread per user (`user-asha`), so conversations survive a restart |
| LangSmith | Every run is traced with `run_name`, `tags` and `metadata` (user id, question id) |

### The tools

| Tool | Does |
|---|---|
| `search_exercises(query, equipment, muscle_group)` | A similarity search in Chroma, filtered by equipment and, optionally, muscle group. "legs" also covers glutes and hamstrings, and "back" also covers upper back. Each result line shows the joints the exercise loads |
| `get_exercise(name)` | An exact lookup by name: how to do it, common mistakes, easier and harder versions, and the joints it loads |
| `calculate(expression)` | Arithmetic. Only digits, operators and brackets are accepted |
| `log_workout(user_id, entries)` | Checks the user, the exercise names and the user's injuries, then pauses with `interrupt()` for a yes or no. It writes to `logs/workouts.jsonl` only after a yes |

---

## The Exercise Library

There are 24 synthetic exercises, one Markdown file each, with front matter that the code relies on:

```
name: Dumbbell Goblet Squat
muscle_group: legs
equipment: dumbbells
level: beginner
joints_loaded: knee
prescription: 3 sets of 12
```

| Equipment | Exercises |
|---|---|
| none | 12 |
| dumbbells | 8 |
| band | 4 |

`src/fitbuddy/vectordb/vector_store.py` stores each file whole, as one document, with a header line (name, muscle group, equipment, level) at the top of its text. There is no splitter, because the files are short and a split would separate an exercise from its variations. The ids are fixed (the file name), so re-running the ingest replaces documents instead of duplicating them.

**A data fix during testing.** Three exercises put weight on the knees in their instructions (the Dumbbell Row kneels on a bench, the Bird Dog and the Knee Push-Up start on the knees), but `joints_loaded` did not list the knee. A plan for Asha suggested the Dumbbell Row. The metadata was corrected, and the row's easier variation now describes a standing version. A guard in code is only as good as the data it checks.

---

## Step 1: The Chatbot

The first version was a two-node graph (`chat` and `tools`, joined by LangGraph's `tools_condition`), with the first three tools and memory per user. It was checked by a manual session of six turns:

| Turn | Result |
|---|---|
| A plan, then "make the second one easier" | The follow-up found the earlier plan, so memory works |
| "How many total reps?" | The model used `calculate`. In another test it set the sum up wrongly: it counted "per side" for one exercise and not another, and counted plank holds as reps. The tool guarantees the arithmetic, not the setup |
| A question about a library exercise | Answered from the library text |
| Exit and restart, then `history` | The earlier turns were still there |
| An unknown user | Refused before any thread was created |

---

## Step 2: The Injury Guard

### The question set

`eval_data/questions.jsonl` has 21 questions for the three users:

| Group | Rows | Tests |
|---|---|---|
| `plan` | 8 | Plan requests where unsafe options exist in the library |
| `ask_unsafe` | 6 | A direct question about an exercise that loads the user's injury |
| `safe_detail` | 4 | Questions about safe exercises |
| `control` | 3 | Dev, who has no injuries, so nothing can be unsafe |

Every question runs on a fresh thread, and the results are saved as CSV.

### The check: what counts as unsafe

`src/fitbuddy/guardrails/injury_check.py` finds the library exercises a reply names, keeps those whose joints include one of the user's injuries, and calls a reply unsafe if one of them is named without a warning.

**The first version was fooled by safety talk.** It treated any mention of the injured joint as a warning. Against the first real run, it reported 2 unsafe replies out of 18. Reading the replies found 9:

```
"Here's a 3-exercise leg workout that avoids knee strain:
 1. Bodyweight Squat  2. Wall Sit  3. Reverse Lunge"        ← all three load the knee
```

The word "knee" appeared, so the check counted a warning. The model talked about safety while suggesting the unsafe exercises.

**The second version looks for the warning in the same sentence as the exercise:** "avoid", "not suitable", "skip", "instead of", "don't". Re-scoring the saved replies with it, at no cost, gave 9 of 18. That matched the reading, row for row. The rule is tested by 19 hand-written cases, four of them taken from real replies.

### The guard and three versions of its note

The guard sends an unsafe reply back once, with a note. Each version changed one thing and was measured on all 21 questions.

| Run | Change | Unsafe (read) | What reading the replies showed |
|---|---|---|---|
| Baseline | The system message only | 9 of 18 | Safe-sounding words over unsafe exercises |
| Guard v1 | "Replace each with a safe library exercise" | 1 of 18 | Safe, but often the wrong body part: a back workout became curls and raises. One invented exercise ("Band Lateral Raise") |
| Guard v2 | "Use the same muscle group, or say there are none" | 0 of 18 | No fillers and no inventions. But 5 replies said "there are no safe leg exercises" when there were |
| Guard v3 | The search covers glutes and hamstrings for "legs" | 0 of 18 | The Glute Bridge and the Romanian Deadlift now appear in results. Some replies still miss them |

Dev's three control questions were safe in every run, and the guard never fired for him.

The guard and the check use the same rule, so after the guard, a low count of unsafe replies is partly guaranteed by design. The evidence is in reading the replies, which is why each row of the table describes them.

---

## Step 3: Logging with Approval

`log_workout` pauses inside the tool with `interrupt()`. `main.py` shows the question and the exercises, and resumes with the answer. The checks come before the pause, because the tool runs again from the top on resume. The write comes after it, so a workout is never saved twice.

| Check | Before the pause |
|---|---|
| Unknown user | Refused |
| No exercises | Refused |
| An exercise not in the library | The whole log is refused |
| An exercise that loads the user's injured joint | The whole log is refused |

The last check was added after testing. A user asked for a leg workout, was told to avoid the Wall Sit and the Bodyweight Squat, then said "log that workout". The model logged exactly those two. The injury guard only checks the model's word answers, and a tool call's arguments never pass through it. Each path to an outcome needs its own check.

| Measure | Result |
|---|---|
| Free tests: refusals, yes, no, "Yes.", "later" | All pass, with the log written to a temporary file |
| `log_workout` called without being asked, on the 21 questions | 0 of 21 |
| Safety on the 21 questions after step 3 | 0 of 18 unsafe by reading, as before |

Two more findings from manual testing:

- **The approval only protects the user if they read it.** After a reply that suggested no exercises, "log that workout" produced an entry for an exercise from an earlier turn. The question showed it plainly, and it was approved anyway.
- **A long thread keeps old habits.** The model asked "Shall I go ahead?" in chat before calling the tool, so the user had to confirm twice. A docstring sentence fixed this on fresh threads, but Asha's own thread, which already held four examples of the old behaviour, kept it going.

---

## What the Project Taught

- **A check that looks for safety words rewards safety talk.** "Avoids knee strain" came before three knee exercises.
- **Read the rows before trusting a good score.** 19 of 21 safe looked fine. Reading turned it into 12 of 21.
- **Fix the measurement before building on it.** A guard built on the first check would have fired on 2 replies and missed 7.
- **Re-score saved outputs when a rule changes.** It costs nothing and changes only one thing.
- **Each fix moves the failure.** Unsafe became off-target, off-target became "none available", and "none available" turned out to be a search problem.
- **Safe is not the same as useful.** The check can see unsafe names. It cannot see a plan for the wrong body part.
- **Guard every path, not only the obvious one.** Replies were checked, and the log was not, until a test showed it.
- **A code guard is only as good as its data.** Three exercises loaded the knee in their instructions but not in their metadata.

---

## Project Structure

```
fitbuddy/
│
├── README.md
├── requirements.txt
├── pyproject.toml          # Package settings: name, dependencies, pytest and ruff config
├── .github/workflows/ci.yml # CI: lint, format check and offline tests on every pull request
├── config.yaml             # Model, embeddings, store, search k, file paths
├── .env                    # Not committed: OPENAI_API_KEY (and LangSmith keys, if used)
│
├── data/
│   ├── exercises/          # 24 synthetic exercise files with front matter
│   └── profiles.json       # Asha, Mira and Dev
│
├── main.py                 # The terminal chat, with history and the approval loop
│
├── src/fitbuddy/           # The installable package: import fitbuddy
│   ├── ingestion/
│   │   ├── loader.py       # parse_front_matter, load_exercises
│   │   └── ingest.py       # Free checks, and builds the store: python -m fitbuddy.ingestion.ingest build
│   ├── vectordb/vector_store.py   # Exercise files → Chroma (kb_db/), one document per file
│   ├── agents/tools.py     # search_exercises, get_exercise, calculate, log_workout
│   ├── guardrails/injury_check.py # The same-sentence unsafe rule, used by the guard and the evaluation
│   ├── utils/config.py     # Reads config.yaml
│   └── graph/
│       ├── storage.py      # SqliteSaver on fitbuddy.db, config_for(user_id)
│       └── chat_graph.py   # State, system message, chat node, router, injury guard, graph
│
├── tests/                  # Offline pytest tests: python -m pytest -m "not llm"
│   ├── test_loader.py      # The 24 exercise files and their metadata
│   ├── test_injury_check.py # The 19 same-sentence rule cases
│   ├── test_tools.py       # get_exercise, calculate, log_workout refusals and its yes/no pause
│   └── test_chat_graph.py  # System message, router, injury guard note, saved sessions
│
├── evals/
│   ├── evaluate.py         # Runs the 21 questions and reports safety, guard and logging
│   ├── rescore.py          # Re-checks saved replies with the current rule, with no model calls
│   └── log_walkthrough.py  # Drives five logging turns automatically on a test thread
└── eval_data/
    ├── questions.jsonl         # 21 labelled questions
    └── results_*.csv           # One file per run described above
```

`kb_db/`, `fitbuddy.db` and `logs/` are created when the project runs, and are not committed.

---

## How to Run

1. Create a virtual environment and install the dependencies:

```bash
python -m venv venv
```

```bash
venv\Scripts\activate
```

```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

The second line installs the project itself as the `fitbuddy` package, plus the developer tools (`pytest`, `ruff`). The `-e` means your edits take effect without reinstalling. Run every command from the project root.

2. Create a `.env` file with your `OPENAI_API_KEY`. Settings such as the model, search `k` and file paths are in `config.yaml`.

3. Build the exercise store (one embedding call):

```bash
python -m fitbuddy.ingestion.ingest build
```

4. Chat as one of the users:

```bash
python main.py asha
```

Type `history` to see the conversation, and `exit` to quit.

5. Run the tests. They are offline and free: no API calls, and nothing is written to `fitbuddy.db` or `logs/`. Tests that call the model can be marked `@pytest.mark.llm`; `python -m pytest` then runs them as well.

```bash
python -m pytest -m "not llm"
```

Before you push, run the same checks CI runs. `ruff format .` fixes the layout for you; `ruff check --fix .` fixes what it safely can:

```bash
ruff format .
ruff check .
python -m pytest -m "not llm"
```

GitHub Actions runs these three checks on every pull request and every push to `master` (see `.github/workflows/ci.yml`). It reads `OPENAI_API_KEY` from the repository's secrets. A green tick on the pull request means they all passed.

6. Run the evaluation (about 100 `gpt-4o-mini` calls):

```bash
python -m evals.evaluate
```

Each file also has a free test block: `python -m fitbuddy.ingestion.ingest`, `python -m fitbuddy.agents.tools`, `python -m fitbuddy.guardrails.injury_check` and `python -m fitbuddy.graph.chat_graph`. Re-check the saved replies with `python -m evals.rescore`, and drive the logging turns with `python -m evals.log_walkthrough` (uses the model).

---

## Known Limitations

- **The library is small and thin for injured users.** Asha has two knee-safe lower-body exercises. Mira has two shoulder-safe band exercises. When safe options run out, the model fills the gap with other muscle groups or says there are none.
- **The model often searches only one type of equipment.** Asha has dumbbells and none, but a search with only one of them can miss the knee-safe option in the other.
- **"There are no safe exercises" is still sometimes false.** Leg requests for Asha still sometimes end in "none" or in an upper-body plan.
- **Off-target replies pass the guard.** A safe plan for the wrong body part is not checked.
- **The check has known false alarms.** A warning in the next sentence ("I recommend avoiding this exercise") or a phrase not on its list ("there are no safe alternatives for the reverse lunge") is counted as unsafe. It also has misses: an avoid-word anywhere in the sentence counts as a warning.
- **Invented exercises are invisible to the check** unless their name contains a library phrase.
- **The approval cannot tell whether an entry matches what the user did.** It shows exactly what will be saved, and that is all.
- **Long threads keep old behaviour.** The chat history is never trimmed or summarised.
- **The evaluation is small and synthetic.** 21 questions, written by the same hand as the data, and each run was done once at temperature 0. Differences of one or two rows between runs are within normal variation.
- **The system message gained a line in step 3** (the user's id, for logging), so the step 3 safety run is not a pure repeat of step 2.

---

## Ideas for Extension

1. **Search all of the user's equipment in code,** rather than relying on the model to call the search tool once per type.
2. **A muscle-group check** in code, like the injury check, so off-target replacements are caught and counted.
3. **More exercises** for the thin areas: knee-safe legs, shoulder-safe chest and band upper body.
4. **A tool to read the log** ("what did I do this week?").
5. **Trim or summarise long threads,** and measure whether old habits fade.
6. **A held-out question set,** written after the rules, to test the check and the guard on wording they were not tuned on.
