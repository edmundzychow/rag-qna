from pathlib import Path
from time import sleep

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_qna.document_loader import load_langchain_docs

# The Gemini free tier allows 100 embeddings per minute, one per chunk.
BATCH_SIZE = 90


def split_documents(docs: list[Document], chunk_size=1000, chunk_overlap=200) -> list[Document]:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_splits = text_splitter.split_documents(docs)
    print(f"Split documentation into {len(all_splits)} chunks.")
    return all_splits


def get_vector_store(embedding_model: str) -> VectorStore:
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
    cache = Path(__file__).parents[2] / ".cache" / f"{embedding_model.replace('/', '_')}.json"

    if cache.exists():
        print(f"Loading cached vectors from {cache}")
        return InMemoryVectorStore.load(str(cache), embeddings)
    print(f"Loading vectors from {embedding_model}")
    splits = split_documents(load_langchain_docs())
    vector_store = InMemoryVectorStore(embeddings)
    for start in range(0, len(splits), BATCH_SIZE):
        if start:
            sleep(60)
        vector_store.add_documents(documents=splits[start:start + BATCH_SIZE])
        print(f"Indexed {len(vector_store.store)}/{len(splits)} chunks.")
    vector_store.dump(str(cache))
    return vector_store
