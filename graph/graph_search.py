import os
import time

from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, Settings
from llama_index.core import PropertyGraphIndex
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor

# Load Environment Variables
load_dotenv()

# Configure AI Models
Settings.llm = GoogleGenAI(
    model="models/gemini-3.5-flash-lite", 
    api_key=os.environ.get("GOOGLE_API_KEY")
)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Connect to Neo4j
print("Connecting to Neo4j...")
graph_store = Neo4jPropertyGraphStore(
    username=os.environ.get("NEO4J_USERNAME"),
    password=os.environ.get("NEO4J_PASSWORD"),
    url=os.environ.get("NEO4J_URI"),
    database=""
)

# Load Synthetic Data
print("Loading documents...")
documents = SimpleDirectoryReader(
    input_dir="../fictional_data/synthetic_data", 
    recursive=True
).load_data()

# Build the Property Graph
print("Extracting entities and relationships. This will take a few minutes...")

# Create a rate-limited extractor (only 1 or 2 requests at a time)
extractor = SimpleLLMPathExtractor(
    llm=Settings.llm, 
    max_paths_per_chunk=10, 
    num_workers=2  # Throttle the parallel API calls to avoid 429s
)
index = PropertyGraphIndex.from_documents(
    [],
    property_graph_store=graph_store,
    kg_extractors=[extractor],
)

# Process one document at a time with a hard pause
for i, doc in enumerate(documents):
    print(f"\nProcessing document {i+1} of {len(documents)}...")
    try:
        index.insert(doc)
        # Sleep for 5 seconds (ensures max 12 requests per minute)
        print("Sleeping 5 seconds to respect Gemini rate limits...")
        time.sleep(5)
    except Exception as e:
        # If a single document is large and splits into multiple chunks, 
        # it might still trigger a 429. This catches it and waits for the quota to reset.
        print(f"\nRate limit hit. Pausing for 120 seconds to reset quota...")
        time.sleep(120)
        index.insert(doc) # Retry the document
        print("Resuming...")

# Create the Graph Query Engine
query_engine = index.as_query_engine(
    include_text=True,  # Return the original text alongside graph nodes
)

if __name__ == "__main__":
    print("\n✅ GraphRAG System Ready!")
    
    while True:
        user_query = input("\nAsk a relational question: ")
        if user_query.lower() in ['exit', 'quit']:
            break
            
        print("Traversing Knowledge Graph...")
        response = query_engine.query(user_query)
        print(f"\nAnswer: {response.response}")