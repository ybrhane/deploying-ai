import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv("../../05_src/.secrets")

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma


# Resolve to the project folder: .../05_src/assignment_chat
BASE_DIR = Path(__file__).resolve().parent.parent
PERSIST_DIR = str(BASE_DIR / "data" / "chroma")
COLLECTION  = "googl_news"   # must match what you used when building

# Re-open your persisted store
def get_vectorstore():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(persist_directory=PERSIST_DIR, collection_name=COLLECTION, embedding_function=embeddings)

# Pure semantic retrieval
def search_topk(query: str, k: int = 3):
    vs = get_vectorstore()
    retriever = vs.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)  # returns list[Document]

