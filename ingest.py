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