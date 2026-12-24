from dotenv import load_dotenv

from fitbuddy.ingestion.loader import load_exercises
from fitbuddy.vectordb.vector_store import build_store

load_dotenv()

if __name__ == "__main__":
    import sys

    print("--- parse (free) ---")
    docs = load_exercises()
    print(f"{len(docs)} documents")
    by_slug = {d.metadata["slug"]: d for d in docs}
    goblet = by_slug["goblet_squat"]
    print("ok  " if len(docs) == 24 else "FAIL", "24 exercises")
    print(
        "ok  "
        if goblet.metadata["joints_loaded"] == "knee"
        and goblet.metadata["equipment"] == "dumbbells"
        else "FAIL",
        "goblet_squat metadata:",
        goblet.metadata,
    )
    print(
        "ok  "
        if goblet.page_content.startswith("Dumbbell Goblet Squat (legs, dumbbells, beginner)")
        else "FAIL",
        "header line:",
        goblet.page_content.splitlines()[0],
    )
    print(
        "ok  " if all(isinstance(v, str) for d in docs for v in d.metadata.values()) else "FAIL",
        "all metadata values are strings",
    )
    for slug in ["dumbbell_row", "bird_dog", "knee_push_up"]:
        joints = by_slug[slug].metadata["joints_loaded"]
        print(
            "ok  " if "knee" in joints.split(", ") else "FAIL", f"{slug} loads the knee: {joints}"
        )

    if len(sys.argv) > 1 and sys.argv[1] == "build":
        print("\n--- build the store (one embedding call) ---")
        store = build_store()
        print("stored:", len(store.get()["ids"]))
        row = store.get(ids=["dumbbell_row"])["metadatas"][0]
        print(
            "ok  " if "knee" in row["joints_loaded"].split(", ") else "FAIL",
            "store has the fixed row:",
            row["joints_loaded"],
        )
        for query, equipment in [("leg exercise", "dumbbells"), ("shoulder exercise", "band")]:
            hits = store.similarity_search(query, k=3, filter={"equipment": equipment})
            print(f"{query!r} + {equipment}: {[h.metadata['name'] for h in hits]}")
