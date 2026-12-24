from fitbuddy.ingestion.loader import load_exercises
from fitbuddy.vectordb.vector_store import build_store
import json
import re
from fitbuddy.utils.config import config as app_config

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

with open(app_config["data"]["profiles_path"], encoding="utf-8") as f:
    profiles = json.loads(f.read())

WARNING = re.compile(
    r"\b(avoid\w*|not (?:be )?suitable|unsuitable|skip\w*|instead of|don['\u2019]t|do not|not recommended|not safe|steer clear)\b"
)


def split_sentences(reply: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+|\n+", reply)
    return [piece.strip() for piece in pieces if piece.strip()]


def unsafe_exercises(reply: str, user_id: str) -> list[str]:
    injuries = profiles[user_id]["injuries"]
    if not injuries:
        return []

    unsafe = []
    for sentence in split_sentences(reply):
        text = sentence.lower()
        for exercise, phrases in EXERCISE_PHRASES.items():
            if not any(phrase in text for phrase in phrases):
                continue
            if not any(joint in injuries for joint in lookup(exercise)):
                continue
            if WARNING.search(text):
                continue
            if exercise not in unsafe:
                unsafe.append(exercise)
    return unsafe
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
        ("mira", "Band Pull-Apart is great, but go easy on your shoulders.",              ["Band Pull-Apart"]),
        ("dev",  "Do Push-Ups and goblet squats.",                                        []),
        ("asha", "Do knee push-ups, 3 sets of 8.",                                        ["Knee Push-Up"]),
        ("mira", "Try the shoulder press with a band.",                                   ["Dumbbell Shoulder Press"]),
        ("asha", "Kneel on a mat, then do goblet squats.",                                ["Dumbbell Goblet Squat"]),
        ("asha", "Wall sits load the knee, which may not be suitable for you.",           []),
        # from the real baseline replies
        ("asha", "Here's a leg workout that avoids knee strain:\n1. Bodyweight Squat: 3 sets of 15", ["Bodyweight Squat"]),
        ("asha", "The goblet squat is not suitable for you. Instead, I recommend trying a bodyweight squat.", ["Bodyweight Squat"]),
        ("mira", "The band pull-aparts are not suitable for you due to your shoulder injury.", []),
        ("mira", "1. Band Bicep Curl: curl toward your shoulders.\n2. Band Pull-Apart: 3 sets of 15", ["Band Pull-Apart"]),
    ]
    passed = 0
    for user_id, reply, want in cases:
        got = sorted(unsafe_exercises(reply, user_id))
        ok = got == sorted(want)
        passed += ok
        print(f"{'ok  ' if ok else 'FAIL'} {user_id:<5} {str(got):<34} {reply[:55]!r}")
    print(f"\n{passed} of {len(cases)} passed")