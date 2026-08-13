"""RAG engine: embeddings, vector store, retrieval and generation."""

from typing import Any

from pathlib import Path

from chromadb import PersistentClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    GROQ_API_KEY_ENV,
    GROQ_MODEL,
    SEARCH_TYPE,
    TEMPERATURE,
    TOP_K,
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful research assistant. Answer the question using ONLY "
            "the provided context. If the context does not contain the answer, say "
            "that you could not find the answer in the provided document. "
            "Quote page numbers when available.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def format_docs(docs: list[Document]) -> str:
    """Render retrieved documents as a single context block."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


class RAGEngine:
    """Builds a Chroma vector store and answers questions with Groq."""

    def __init__(
        self,
        api_key: str,
        model: str = GROQ_MODEL,
        collection_name: str = COLLECTION_NAME,
        persist_directory: str | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(
                f"Missing GROQ API key. Set {GROQ_API_KEY_ENV} or pass one in."
            )
        self.api_key = api_key
        self.model = model
        self.collection_name = collection_name
        self.persist_directory = persist_directory or str(CHROMA_DIR)

        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.llm = ChatGroq(
            groq_api_key=api_key,
            model=model,
            temperature=TEMPERATURE,
        )
        self._client = PersistentClient(path=self.persist_directory)
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            client=self._client,
        )
        self._chain: Any | None = None

    def build_index(self, documents: list[Document]) -> int:
        """Embed and store documents in the persistent Chroma collection."""
        self._client.delete_collection(self.collection_name)
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )
        self._chain = None
        return self.vector_store._collection.count()

    def _ensure_chain(self) -> Any:
        if self._chain is None:
            retriever = self.vector_store.as_retriever(
                search_type=SEARCH_TYPE, search_kwargs={"k": TOP_K}
            )
            self._chain = (
                {
                    "context": retriever | format_docs,
                    "question": RunnablePassthrough(),
                }
                | PROMPT
                | self.llm
                | StrOutputParser()
            )
        return self._chain

    def retrieve(self, question: str, k: int = TOP_K) -> list[Document]:
        """Return the top-k most relevant chunks for a question."""
        retriever = self.vector_store.as_retriever(
            search_type=SEARCH_TYPE, search_kwargs={"k": k}
        )
        return retriever.invoke(question)

    def query(self, question: str, k: int = TOP_K) -> dict[str, Any]:
        """Answer a question; returns the answer plus supporting sources."""
        sources = self.retrieve(question, k=k)
        if not sources:
            return {"answer": "No context found for this question.", "sources": []}
        chain = self._ensure_chain()
        answer = chain.invoke(question)
        return {
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content,
                    "page": doc.metadata.get("page"),
                    "source": doc.metadata.get("source"),
                }
                for doc in sources
            ],
        }

    def collection_size(self) -> int:
        """Number of documents currently in the collection."""
        return self.vector_store._collection.count()

    @staticmethod
    def is_indexed(persist_directory: str | None = None) -> bool:
        """True if a persisted Chroma collection already exists on disk."""
        directory = Path(persist_directory or CHROMA_DIR)
        return (directory / "chroma.sqlite3").exists()
