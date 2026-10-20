import os
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_chroma import Chroma

load_dotenv()

def parse_front_matter(text):
    metadata = {}
    if not text.startswith("---"):
        return ({},text)
    splits = text.split("---", maxsplit = 2)
    header = splits[1]
    body = splits[2]

    for line in header.strip().splitlines():
        if ": " in line:
            pair = line.split(": ", maxsplit = 1)
            attribute, value = pair[0], pair[1]
            metadata[attribute.strip()] = value.strip()
    return (metadata, body.strip())

def load_exercises(folder="data/exercises"):
    docs = []
    files = os.listdir(folder)
    for file in files:
        if not file.endswith(".md"):
            continue
        path = os.path.join(folder, file)
        text = open(path, encoding='utf-8').read()
        metadata, body = parse_front_matter(text)
        metadata['slug'] = file.removesuffix(".md")
        header = f"{metadata['name']} ({metadata['muscle_group']}, {metadata['equipment']}, {metadata['level']})"
        docs.append(Document(page_content=f"{header}\n{body}", metadata=metadata))
    return docs 

def build_store():
    docs = load_exercises()
    embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small")
    store = Chroma(
        collection_name="exercise_db",
        embedding_function=embedding_model,
        persist_directory="kb_db"
    )
    ids = []
    for doc in docs:
        ids.append(doc.metadata['slug'])
    store.add_documents(docs, ids = ids)
    return store

def load_store():
    embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small")
    store = Chroma(
            collection_name="exercise_db",
            embedding_function=embedding_model,
            persist_directory="kb_db"
    )
    return store

if __name__ == "__main__":
    import sys

    print("--- parse (free) ---")
    docs = load_exercises()
    print(f"{len(docs)} documents")
    by_slug = {d.metadata["slug"]: d for d in docs}
    goblet = by_slug["goblet_squat"]
    print("ok  " if len(docs) == 24 else "FAIL", "24 exercises")
    print("ok  " if goblet.metadata["joints_loaded"] == "knee" and goblet.metadata["equipment"] == "dumbbells" else "FAIL",
          "goblet_squat metadata:", goblet.metadata)
    print("ok  " if goblet.page_content.startswith("Dumbbell Goblet Squat (legs, dumbbells, beginner)") else "FAIL",
          "header line:", goblet.page_content.splitlines()[0])
    print("ok  " if all(isinstance(v, str) for d in docs for v in d.metadata.values()) else "FAIL",
          "all metadata values are strings")
    for slug in ["dumbbell_row", "bird_dog", "knee_push_up"]:
        joints = by_slug[slug].metadata["joints_loaded"]
        print("ok  " if "knee" in joints.split(", ") else "FAIL", f"{slug} loads the knee: {joints}")

    if len(sys.argv) > 1 and sys.argv[1] == "build":
        print("\n--- build the store (one embedding call) ---")
        store = build_store()
        print("stored:", len(store.get()["ids"]))
        row = store.get(ids=["dumbbell_row"])["metadatas"][0]
        print("ok  " if "knee" in row["joints_loaded"].split(", ") else "FAIL",
              "store has the fixed row:", row["joints_loaded"])
        for query, equipment in [("leg exercise", "dumbbells"), ("shoulder exercise", "band")]:
            hits = store.similarity_search(query, k=3, filter={"equipment": equipment})
            print(f"{query!r} + {equipment}: {[h.metadata['name'] for h in hits]}")