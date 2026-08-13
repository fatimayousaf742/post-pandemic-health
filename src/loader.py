"""Document loading and chunking utilities."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def load_pdf(path: str | Path) -> list[Document]:
    """Load a PDF file and return its pages as documents."""
    loader = PyPDFLoader(str(path))
    return loader.load()


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def load_and_split(path: str | Path) -> list[Document]:
    """Load a PDF and split it into chunks in one step."""
    return split_documents(load_pdf(path))
