import qdrant_client
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore

from src.config import DATA_DIR, QDRANT_COLLECTION, QDRANT_PATH, configure_settings


def ingest_vector_store(recreate: bool = False) -> VectorStoreIndex:
    """Load engineering documents from DATA_DIR and persist embeddings into local Qdrant."""
    configure_settings()

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    client = qdrant_client.QdrantClient(path=QDRANT_PATH)

    if recreate and client.collection_exists(QDRANT_COLLECTION):
        client.delete_collection(QDRANT_COLLECTION)

    vector_store = QdrantVectorStore(client=client, collection_name=QDRANT_COLLECTION)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    documents = SimpleDirectoryReader(str(DATA_DIR), recursive=True).load_data()
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)

    print(f"Ingested {len(documents)} documents into Qdrant collection '{QDRANT_COLLECTION}'.")
    return index


if __name__ == "__main__":
    vector_index = ingest_vector_store(recreate=True)
    qe = vector_index.as_query_engine(similarity_top_k=4)
    print("\nSanity check query:")
    print(qe.query("How is the core game logic structured?"))
    vector_index.storage_context.vector_store._client.close()