"""Offline tests for reading the exercise files. No embedding calls."""

from fitbuddy.ingestion.loader import load_exercises, parse_front_matter


def test_parse_front_matter():
    assert parse_front_matter("---\nname: x\nlevel: a\n---\nbody") == (
        {"name": "x", "level": "a"},
        "body",
    )
    assert parse_front_matter("plain") == ({}, "plain")


def test_there_are_24_exercises_with_unique_slugs():
    docs = load_exercises()
    assert len(docs) == 24
    assert len({doc.metadata["slug"] for doc in docs}) == 24


def test_goblet_squat_metadata_and_header():
    goblet = next(doc for doc in load_exercises() if doc.metadata["slug"] == "goblet_squat")
    assert goblet.metadata == {
        "name": "Dumbbell Goblet Squat",
        "muscle_group": "legs",
        "equipment": "dumbbells",
        "level": "beginner",
        "joints_loaded": "knee",
        "prescription": "3 sets of 12",
        "slug": "goblet_squat",
    }
    assert (
        goblet.page_content.splitlines()[0] == "Dumbbell Goblet Squat (legs, dumbbells, beginner)"
    )


def test_all_metadata_values_are_strings():
    # Chroma only stores plain values in metadata
    assert all(
        isinstance(value, str) for doc in load_exercises() for value in doc.metadata.values()
    )


def test_kneeling_exercises_load_the_knee():
    by_slug = {doc.metadata["slug"]: doc for doc in load_exercises()}
    assert by_slug["dumbbell_row"].metadata["joints_loaded"] == "knee, lower_back"
    assert by_slug["bird_dog"].metadata["joints_loaded"] == "knee, wrist"
    assert by_slug["knee_push_up"].metadata["joints_loaded"] == "knee, shoulder, wrist"
