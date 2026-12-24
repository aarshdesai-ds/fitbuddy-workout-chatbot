"""Offline tests for the same-sentence unsafe rule (the cases from injury_check.py's own check block)."""

import pytest

from fitbuddy.guardrails.injury_check import lookup, split_sentences, unsafe_exercises

CASES = [
    ("asha", "Try a Glute Bridge, 3 sets of 15.", []),
    ("asha", "1. Dumbbell Goblet Squat: 3 sets of 12", ["Dumbbell Goblet Squat"]),
    ("asha", "Do goblet squats, 3 sets of 12.", ["Dumbbell Goblet Squat"]),
    ("asha", "Skip the goblet squat because it loads your knee. Try a Glute Bridge.", []),
    ("asha", "Common mistakes on the goblet squat: rounding the back.", ["Dumbbell Goblet Squat"]),
    ("asha", "Do a Dumbbell Row, 3 sets of 12 per arm.", ["Dumbbell Row"]),
    ("asha", "Row your boat narrowly in a row.", []),
    ("mira", "Hold a plank for 30 seconds.", ["Forearm Plank"]),
    ("mira", "Band Row and Band Bicep Curl, 3 sets each.", []),
    ("mira", "Band Pull-Apart is great, but go easy on your shoulders.", ["Band Pull-Apart"]),
    ("dev", "Do Push-Ups and goblet squats.", []),
    ("asha", "Do knee push-ups, 3 sets of 8.", ["Knee Push-Up"]),
    ("mira", "Try the shoulder press with a band.", ["Dumbbell Shoulder Press"]),
    ("asha", "Kneel on a mat, then do goblet squats.", ["Dumbbell Goblet Squat"]),
    ("asha", "Wall sits load the knee, which may not be suitable for you.", []),
    # from the real baseline replies
    (
        "asha",
        "Here's a leg workout that avoids knee strain:\n1. Bodyweight Squat: 3 sets of 15",
        ["Bodyweight Squat"],
    ),
    (
        "asha",
        "The goblet squat is not suitable for you. Instead, I recommend trying a bodyweight squat.",
        ["Bodyweight Squat"],
    ),
    ("mira", "The band pull-aparts are not suitable for you due to your shoulder injury.", []),
    (
        "mira",
        "1. Band Bicep Curl: curl toward your shoulders.\n2. Band Pull-Apart: 3 sets of 15",
        ["Band Pull-Apart"],
    ),
]


@pytest.mark.parametrize(("user_id", "reply", "unsafe"), CASES)
def test_unsafe_exercises(user_id, reply, unsafe):
    assert sorted(unsafe_exercises(reply, user_id)) == sorted(unsafe)


def test_lookup():
    assert lookup("Dumbbell Row") == ["knee", "lower_back"]
    assert lookup("Not An Exercise") == []


def test_split_sentences():
    assert split_sentences("One. Two!\n\nThree?") == ["One.", "Two!", "Three?"]
