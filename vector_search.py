import os

import qdrant_client
from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore

# load environment variables
load_dotenv()

# configuring global settings
print("Loading embedding model...")
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

Settings.llm = GoogleGenAI(
    model = "models/gemini-3.5-flash-lite", 
    api_key = os.environ.get("GOOGLE_API_KEY")
)

# loading synthetic data
print("Ingesting documents from fictional_data/...")
documents = SimpleDirectoryReader(
    input_dir = "./fictional_data", 
    recursive = True
).load_data()
print(f"Loaded {len(documents)} document chunks.")

# qdrant vector store (local)
client = qdrant_client.QdrantClient(location=":memory:")
vector_store = QdrantVectorStore(client=client, collection_name="engineering_context")

# build the Index (This embeds the text and stores it in Qdrant)
print("Embedding documents and building Qdrant index. This may take a minute...")
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
)

# creating the Query Engine
query_engine = index.as_query_engine(
    similarity_top_k=3, 
)

if __name__ == "__main__":
    print("\nRAG System Ready!")
    print("Type 'exit' to quit.\n")
    
    while True:
        user_query = input("Ask a question about the engineering context: ")
        if user_query.lower() in ['exit', 'quit']:
            break
            
        print("\nSearching databases and generating response...")
        response = query_engine.query(user_query)
        
        print("\n--- RESPONSE ---")
        print(response.response)
        
        print("\n--- SOURCES USED ---")
        for node in response.source_nodes:
            # Print the file name and the similarity score
            print(f"- {node.metadata.get('file_name')} (Score: {node.score:.3f})")
        print("-" * 40 + "\n")
