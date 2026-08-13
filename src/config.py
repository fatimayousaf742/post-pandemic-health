"""Central configuration for the post-pandemic-health RAG application."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

PDF_PATH = DATA_DIR / "Post_pandemic_health_and_its_sustainabil.pdf"

COLLECTION_NAME = "post_pandemic_health"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
]

TEMPERATURE = 0.1
TOP_K = 4
SEARCH_TYPE = "similarity"

GROQ_API_KEY_ENV = "GROQ_API_KEY"

GROQ_STT_MODEL = "whisper-large-v3"
