import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "fictional_data"
QDRANT_PATH = str(ROOT_DIR / "qdrant_db")
QDRANT_COLLECTION = "engineering_context"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

LLM_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def configure_settings() -> tuple[GoogleGenAI, HuggingFaceEmbedding]:
    """Initialize and register global LlamaIndex LLM and embedding models."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing from your .env file.")

    llm = GoogleGenAI(model=LLM_MODEL, api_key=GOOGLE_API_KEY)
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

    Settings.llm = llm
    Settings.embed_model = embed_model
    return llm, embed_model