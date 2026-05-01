import os

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".doc", ".docx"}


def load_pdf_document(file_path: str) -> list[Document]:
    return PyPDFLoader(file_path).load()


def load_txt_document(file_path: str) -> list[Document]:
    return TextLoader(file_path).load()


def load_doc_document(file_path: str) -> list[Document]:
    return UnstructuredWordDocumentLoader(file_path).load()


def load_docx_document(file_path: str) -> list[Document]:
    return Docx2txtLoader(file_path).load()


def load_document(file_path: str) -> list[Document]:
    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".pdf":
        return load_pdf_document(file_path)
    if extension == ".txt":
        return load_txt_document(file_path)
    if extension == ".doc":
        return load_doc_document(file_path)
    if extension == ".docx":
        return load_docx_document(file_path)
    raise ValueError(f"Unsupported file extension: {extension}")
