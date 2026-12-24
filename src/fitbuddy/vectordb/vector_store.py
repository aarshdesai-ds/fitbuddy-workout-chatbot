from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from fitbuddy.ingestion.loader import load_exercises
from fitbuddy.utils.config import config as app_config

load_dotenv()

def build_store():
    docs = load_exercises()
    embedding_model = OpenAIEmbeddings(model = app_config["embeddings"]["model"])
    store = Chroma(
        collection_name=app_config["vectordb"]["collection_name"],
        embedding_function=embedding_model,
        persist_directory=app_config["vectordb"]["persist_directory"]
    )
    ids = []
    for doc in docs:
        ids.append(doc.metadata['slug'])
    store.add_documents(docs, ids = ids)
    return store

def load_store():
    embedding_model = OpenAIEmbeddings(model = app_config["embeddings"]["model"])
    store = Chroma(
            collection_name=app_config["vectordb"]["collection_name"],
            embedding_function=embedding_model,
            persist_directory=app_config["vectordb"]["persist_directory"]
    )
    return store
