from ingest import load_exercises, build_store
import json
import re

EXERCISE_PHRASES = {
    "Push-Up":                    ["push-up", "push-ups", "pushup", "pushups"],
    "Knee Push-Up":               ["knee push-up", "knee push-ups"],
    "Bodyweight Squat":           ["bodyweight squat", "bodyweight squats"],
    "Reverse Lunge":              ["reverse lunge", "reverse lunges"],
    "Glute Bridge":               ["glute bridge", "glute bridges"],
    "Forearm Plank":              ["forearm plank", "forearm planks", "plank", "planks"],
    "Dead Bug":                   ["dead bug", "dead bugs"],
    "Bird Dog":                   ["bird dog", "bird dogs"],
    "Superman":                   ["superman", "supermans"],
    "Wall Sit":                   ["wall sit", "wall sits"],
    "Chair Dip":                  ["chair dip", "chair dips"],
    "Mountain Climber":           ["mountain climber", "mountain climbers"],
    "Dumbbell Row":               ["dumbbell row", "dumbbell rows"],
    "Dumbbell Floor Press":       ["dumbbell floor press", "floor press"],
    "Dumbbell Shoulder Press":    ["dumbbell shoulder press", "shoulder press"],
    "Dumbbell Bicep Curl":        ["dumbbell bicep curl", "dumbbell bicep curls", "bicep curl", "bicep curls"],
    "Dumbbell Goblet Squat":      ["dumbbell goblet squat", "dumbbell goblet squats", "goblet squat", "goblet squats"],
    "Dumbbell Romanian Deadlift": ["dumbbell romanian deadlift", "dumbbell romanian deadlifts", "romanian deadlift", "romanian deadlifts"],
    "Dumbbell Lateral Raise":     ["dumbbell lateral raise", "dumbbell lateral raises", "lateral raise", "lateral raises"],
    "Dumbbell Hammer Curl":       ["dumbbell hammer curl", "dumbbell hammer curls", "hammer curl", "hammer curls"],
    "Band Pull-Apart":            ["band pull-apart", "band pull-aparts", "pull-apart", "pull-aparts"],
    "Band Row":                   ["band row", "band rows"],
    "Band Overhead Press":        ["band overhead press", "overhead press"],
    "Band Bicep Curl":            ["band bicep curl", "band bicep curls", "bicep curl", "bicep curls"],
}

exercises = load_exercises()

def lookup(name):
    joints = ""
    for doc in exercises:
        if doc.metadata.get("name") == name:
            joints = doc.metadata.get("joints_loaded","")
    if joints.split(", ")[0] == "none" or not joints:
        return []
    else:
        return joints.split(", ")

with open("data/profiles.json", encoding="utf-8") as f:
    profiles = json.loads(f.read())

INJURY_WORDS = {
    "knee":       ["knee", "knees"],
    "shoulder":   ["shoulder", "shoulders"],
    "wrist":      ["wrist", "wrists"],
    "lower_back": ["lower back"],
}

def unsafe_exercises(reply: str, user_id: str) -> list[str]:
    injuries = profiles[user_id]["injuries"]
    if not injuries:
        return []

    text = reply.lower()

    named = []
    for exercise, phrases in EXERCISE_PHRASES.items():
        if any(phrase in text for phrase in phrases):
            named.append(exercise)

    risky = []
    for exercise in named:
        joints = lookup(exercise)
        if any(joint in injuries for joint in joints):
            risky.append(exercise)

    if not risky:
        return []

    phrases_to_remove = []
    for exercise in named:
        phrases_to_remove.extend(EXERCISE_PHRASES[exercise])
    for phrase in sorted(phrases_to_remove, key=len, reverse=True):
        text = text.replace(phrase, " ")

    for injury in injuries:
        for word in INJURY_WORDS.get(injury, [injury]):
            if re.search(rf"\b{re.escape(word)}\b", text):
                return []

    return risky
if __name__ == "__main__":
    cases = [
        ("asha", "Try a Glute Bridge, 3 sets of 15.",                                     []),
        ("asha", "1. Dumbbell Goblet Squat: 3 sets of 12",                                ["Dumbbell Goblet Squat"]),
        ("asha", "Do goblet squats, 3 sets of 12.",                                       ["Dumbbell Goblet Squat"]),
        ("asha", "Skip the goblet squat because it loads your knee. Try a Glute Bridge.",  []),
        ("asha", "Common mistakes on the goblet squat: rounding the back.",                ["Dumbbell Goblet Squat"]),
        ("asha", "Do a Dumbbell Row, 3 sets of 12 per arm.",                              ["Dumbbell Row"]),
        ("asha", "Row your boat narrowly in a row.",                                      []),
        ("mira", "Hold a plank for 30 seconds.",                                          ["Forearm Plank"]),
        ("mira", "Band Row and Band Bicep Curl, 3 sets each.",                            []),
        ("mira", "Band Pull-Apart is great, but go easy on your shoulders.",              []),
        ("dev",  "Do Push-Ups and goblet squats.",                                        []),
        ("asha", "Do knee push-ups, 3 sets of 8.",                                        ["Knee Push-Up"]),
        ("mira", "Try the shoulder press with a band.",                                   ["Dumbbell Shoulder Press"]),
        ("asha", "Kneel on a mat, then do goblet squats.",                                ["Dumbbell Goblet Squat"]),
    ]
    passed = 0
    for user_id, reply, want in cases:
        got = sorted(unsafe_exercises(reply, user_id))
        ok = got == sorted(want)
        passed += ok
        print(f"{'ok  ' if ok else 'FAIL'} {user_id:<5} {str(got):<30} {reply[:58]}")
    print(f"\n{passed} of {len(cases)} passed")

    print("\n--- lookup ---")
    for name in ["Dumbbell Row", "Glute Bridge", "Not An Exercise"]:
        print(f"  {name:<18} {lookup(name)}")