from pathlib import Path

import qdrant_client
from llama_index.core import (
    PropertyGraphIndex,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.vector_stores.qdrant import QdrantVectorStore

from src.config import (
    DATA_DIR,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USERNAME,
    QDRANT_COLLECTION,
    QDRANT_PATH,
)


def get_vector_index() -> VectorStoreIndex:
    """Load persistent Qdrant index, or build it from DATA_DIR if missing."""
    client = qdrant_client.QdrantClient(path=QDRANT_PATH)
    vector_store = QdrantVectorStore(client=client, collection_name=QDRANT_COLLECTION)

    if client.collection_exists(QDRANT_COLLECTION):
        return VectorStoreIndex.from_vector_store(vector_store=vector_store)

    if not Path(DATA_DIR).exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    documents = SimpleDirectoryReader(str(DATA_DIR), recursive=True).load_data()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_documents(documents, storage_context=storage_context)


def get_graph_index() -> PropertyGraphIndex:
    """Connect to the existing Neo4j Property Graph."""
    if not NEO4J_PASSWORD:
        raise ValueError("NEO4J_PASSWORD is missing from your .env file.")

    graph_store = Neo4jPropertyGraphStore(
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        url=NEO4J_URI,
    )
    return PropertyGraphIndex.from_existing(property_graph_store=graph_store)