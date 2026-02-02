"""
Embeddings and ChromaDB setup module.
Handles text chunking, embedding creation, and Chroma collection management.
"""

import os
import hashlib
from typing import List, Optional

from config import CHROMA_DIR, EMBEDDING_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP, API_KEY

try:
    import chromadb
except ImportError:
    chromadb = None

try:
    from langchain.text_splitter import CharacterTextSplitter
except ImportError:
    try:
        from langchain_text_splitters import CharacterTextSplitter
    except ImportError:
        CharacterTextSplitter = None

# Try multiple strategies for embeddings
GooglePalmEmbeddings = None
try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    class GooglePalmEmbeddings(GoogleGenerativeAIEmbeddings):
        """Alias for compatibility"""
        pass
except ImportError:
    try:
        from langchain.embeddings import GooglePalmEmbeddings as GPE
        GooglePalmEmbeddings = GPE
    except ImportError:
        pass

try:
    from langchain.schema import Document
except ImportError:
    try:
        from langchain_core.documents import Document
    except ImportError:
        Document = None


def split_text_into_chunks(text: str) -> List[str]:
    """Split knowledge base text into chunks.

    Args:
        text: Full knowledge base text

    Returns:
        List of text chunks
    """
    if CharacterTextSplitter is not None:
        splitter = CharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        return splitter.split_text(text)
    else:
        # Naive split by paragraphs
        return [p for p in text.split("\n\n") if p.strip()]


def create_documents(chunks: List[str]) -> List:
    """Convert text chunks into Document objects.

    Args:
        chunks: List of text chunks

    Returns:
        List of Document-like objects
    """
    docs = []
    for i, c in enumerate(chunks):
        if Document is not None:
            docs.append(Document(page_content=c, metadata={"chunk": i}))
        else:
            # Fallback simple object
            class SimpleDoc:
                def __init__(self, content, metadata):
                    self.page_content = content
                    self.metadata = metadata

            docs.append(SimpleDoc(page_content=c, metadata={"chunk": i}))
    return docs


def get_embedding_model():
    """Return an embeddings object for creating vector embeddings.

    Tries multiple strategies:
    1. Google GenerativeAI embeddings (if API key available)
    2. Sentence Transformers (semantic embeddings)
    3. Dummy hash-based embeddings (fallback)

    Returns:
        Embeddings object with embed_documents and embed_query methods
    """
    # Try Sentence Transformers (works locally, no API key needed)
    try:
        from sentence_transformers import SentenceTransformer
        print("✓ Using Sentence Transformers (all-MiniLM-L6-v2 - fast, small)")
        
        class SentenceTransformerWrapper:
            def __init__(self):
                # Use a fast, compact model for low-latency embeddings
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
            
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                embeddings = self.model.encode(texts, convert_to_tensor=False, show_progress_bar=False)
                return [emb.tolist() for emb in embeddings]
            
            def embed_query(self, text: str) -> List[float]:
                return self.model.encode(text, convert_to_tensor=False, show_progress_bar=False).tolist()
        
        return SentenceTransformerWrapper()
    except Exception as e:
        print(f"⚠ Sentence Transformers failed: {e}")

    # If Google Palm embeddings are available and API key present, try them next
    if GooglePalmEmbeddings is not None and API_KEY:
        try:
            emb = GooglePalmEmbeddings(model=EMBEDDING_MODEL_NAME, api_key=API_KEY)
            print("✓ Using Google Palm Embeddings")
            return emb
        except Exception as e:
            print(f"⚠ Google embeddings failed: {e}")

    # Fallback: dummy embedding using SHA256 hash
    print("⚠ Using dummy hash-based embeddings (fallback)")

    class DummyEmbeddings:
        def __init__(self, dim=384):  # Use 384 to match Chroma's default
            self.dim = dim

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            out = []
            for t in texts:
                h = hashlib.sha256(t.encode("utf-8")).digest()
                vec = [b for b in h]
                while len(vec) < self.dim:
                    vec = vec + vec
                vec = vec[: self.dim]
                out.append([x / 255.0 for x in vec])
            return out

        def embed_query(self, text: str) -> List[float]:
            return self.embed_documents([text])[0]

    return DummyEmbeddings()


def init_chroma_collection(docs: List, persist_directory: str = CHROMA_DIR) -> Optional:
    """Create a Chroma client and store documents with embeddings.

    Args:
        docs: List of Document objects with page_content and metadata
        persist_directory: Path to store Chroma database

    Returns:
        Chroma collection object, or None if ChromaDB not available
    """
    if chromadb is None:
        print("⚠ ChromaDB not installed; skipping persistent vector DB creation")
        return None

    try:
        # Use new Chroma API (PersistentClient)
        client = chromadb.PersistentClient(path=persist_directory)
        print(f"✓ Chroma client initialized at {persist_directory}")
    except Exception as e:
        print(f"✗ Failed to initialize Chroma client: {e}")
        return None

    collection_name = "techgear_kb"
    try:
        collection = client.get_collection(name=collection_name)
        print(f"✓ Loaded existing Chroma collection '{collection_name}'")
    except Exception:
        collection = client.create_collection(name=collection_name)
        print(f"✓ Created new Chroma collection '{collection_name}'")

    # Check if already populated
    try:
        count = collection.count()
        if count > 0:
            print(f"✓ Collection already has {count} documents; skipping re-ingest")
            return collection
    except Exception:
        pass

    # Get embeddings
    texts = [d.page_content for d in docs]

    # Attempt to compute embeddings with the preferred embedding model; if that fails,
    # fall back to a deterministic dummy SHA256-based embedding so ingestion can proceed.
    try:
        emb_model = get_embedding_model()
        embeddings = emb_model.embed_documents(texts)
    except Exception as e:
        print(f"✗ Embedding failed: {e}; falling back to dummy hash embeddings")
        # Dummy embedding: SHA256 -> byte values scaled to [0,1], repeated/truncated to 384 dims
        def _dummy_embed(t: str, dim: int = 384):
            h = hashlib.sha256(t.encode("utf-8")).digest()
            vec = [b for b in h]
            while len(vec) < dim:
                vec = vec + vec
            vec = vec[:dim]
            return [x / 255.0 for x in vec]

        embeddings = [_dummy_embed(t) for t in texts]

    # Add to Chroma
    ids = [f"doc_{i}" for i in range(len(texts))]
    metadatas = [getattr(d, "metadata", {}) or {} for d in docs]

    try:
        collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
        print(f"✓ Stored {len(texts)} documents in Chroma collection")
        return collection
    except Exception as e:
        print(f"✗ Failed to add documents to Chroma: {e}")
        return None
