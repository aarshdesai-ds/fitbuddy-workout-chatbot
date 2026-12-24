from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma
from fitbuddy.ingestion.loader import load_exercises

load_dotenv()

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
