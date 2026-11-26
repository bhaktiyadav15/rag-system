import time

from google.genai.errors import APIError
from llama_index.core import PropertyGraphIndex, SimpleDirectoryReader
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore

from src.config import (
    DATA_DIR,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USERNAME,
    configure_settings,
)


def ingest_graph_store() -> PropertyGraphIndex:
    """Extract entities/relationships from DATA_DIR and persist them into Neo4j."""
    llm, _ = configure_settings()

    if not NEO4J_PASSWORD:
        raise ValueError("NEO4J_PASSWORD is missing from your .env file.")
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    graph_store = Neo4jPropertyGraphStore(
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        url=NEO4J_URI,
    )

    kg_extractor = SimpleLLMPathExtractor(
        llm=llm,
        max_paths_per_chunk=10,
        num_workers=2,  # Throttled for Gemini 15 RPM free tier
    )

    documents = SimpleDirectoryReader(str(DATA_DIR), recursive=True).load_data()
    index = PropertyGraphIndex.from_existing(
        property_graph_store=graph_store,
        kg_extractors=[kg_extractor],
    )

    for idx, doc in enumerate(documents, start=1):
        print(f"[{idx}/{len(documents)}] Extracting graph triplets...")
        try:
            index.insert(doc)
            time.sleep(5)
        except APIError as e:
            print(f"Rate limit or API error ({e}). Waiting 120s before retrying...")
            time.sleep(120)
            index.insert(doc)

    print(f"Finished ingesting {len(documents)} documents into Neo4j.")
    return index


if __name__ == "__main__":
    ingest_graph_store()