import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    RETRIEVER_TOP_K,
)
from .embeddings import get_embeddings


def initialize_vector_db(
    documents: list[Document],
) -> tuple[Chroma, VectorStoreRetriever]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    splitted_documents = splitter.split_documents(documents)

    client = chromadb.PersistentClient(
        path=CHROMA_PERSIST_PATH,
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    vector_db = Chroma.from_documents(
        documents=splitted_documents,
        embedding=get_embeddings(),
        client=client,
        collection_name=CHROMA_COLLECTION_NAME,
    )

    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_TOP_K},
    )

    return vector_db, retriever


def seek_information_in_documents(
    query: str,
    retriever: VectorStoreRetriever | None,
) -> str:
    if retriever is None:
        return ""

    chunks = retriever.invoke(query)
    return "".join(chunk.page_content for chunk in chunks)
