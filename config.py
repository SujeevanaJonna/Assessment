"""
Configuration module for TechGear RAG Chatbot.
Loads environment variables and defines global settings.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
API_KEY = GOOGLE_API_KEY  # Alias for convenience
if not GOOGLE_API_KEY:
    print("Warning: GOOGLE_API_KEY not set in environment. Create a .env file with it.")

# ChromaDB Configuration
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
# Use a Google Embedding model name when using Google Generative AI embeddings.
# The model name should be prefixed with 'models/' for the google-generativeai client.
EMBEDDING_MODEL_NAME = "models/textembedding-gecko-001"

# FastAPI Configuration
API_HOST = "127.0.0.1"
API_PORT = 8000

# Knowledge Base Settings
NUM_PRODUCTS = 260
CHUNK_SIZE = 800
CHUNK_OVERLAP = 50
RETRIEVAL_TOP_K = 10
