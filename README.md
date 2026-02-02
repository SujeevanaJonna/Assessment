# TechGear RAG Chatbot

A Retrieval Augmented Generation (RAG) chatbot application for TechGear Electronics using ChromaDB, LangChain, LangGraph, and FastAPI.

## Features

- **260+ Products**: Programmatically generated tech product catalog (smartwatches, earbuds, power banks, etc.)
- **Smart Classification**: Query classifier routes to appropriate agent (Greeting, Help, Product Info, Returns, Escalation)
- **RAG-powered Responses**: Retrieves relevant product info from ChromaDB and uses Gemini AI to generate answers
- **LangGraph Workflow**: Multi-node workflow with conditional routing logic
- **REST API**: FastAPI `/chat` endpoint for easy integration
- **Persistent Storage**: ChromaDB with local persistence

## Project Structure

```
/home/labuser/Assessment/
├── config.py          # Configuration and settings
├── products.py        # Product generation and KB building
├── embeddings.py      # ChromaDB and embedding setup
├── rag_chain.py       # RAG responder implementation
├── workflow.py        # LangGraph workflow nodes and routing
├── app.py             # FastAPI application
├── requirements.txt   # Python dependencies
├── .env               # Environment variables (API key)
└── chroma_db/         # Persistent ChromaDB storage (auto-created)
```

## Installation

1. **Clone or navigate to the project**:
   ```bash
   cd /home/labuser/Assessment
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify `.env` file**:
   The `.env` file should contain your Google API key:
   ```
   GOOGLE_API_KEY=AIzaSyAMvUID6Hf9LcLbdeAyAiSgNyCnQipNxsA
   ```

## Running the Application

### Start the Server

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Or using Python directly:

```bash
python app.py
```

The server will:
1. Generate 260 products
2. Build and split the knowledge base into chunks
3. Create embeddings and store in ChromaDB
4. Initialize the LangGraph workflow
5. Listen on `http://127.0.0.1:8000`

### API Endpoints

#### Root Endpoint
```bash
curl http://127.0.0.1:8000/
```

#### Health Check
```bash
curl http://127.0.0.1:8000/health
```

#### Chat Endpoint (POST)
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"Tell me about smartwatches"}'
```

#### API Documentation
- **Swagger UI**: http://127.0.0.1:8000/docs
- **ReDoc**: http://127.0.0.1:8000/redoc

## Example Queries

### Product Information
```json
{"query": "What smartwatches do you have?"}
{"query": "Tell me about Power Bank Ultra"}
{"query": "What's the price of earbuds?"}
```

### Warranty & Returns
```json
{"query": "What's your return policy?"}
{"query": "How long is the warranty?"}
{"query": "Can I exchange a product?"}
```

### Greeting & Help
```json
{"query": "Hello!"}
{"query": "Help me find a product"}
{"query": "Goodbye"}
```

## Query Classification

The chatbot classifies queries into:
- **GREETING** → Greeting Agent (responds with welcome message)
- **FAREWELL** → Greeting Agent (responds with goodbye)
- **HELP** → Help Agent (explains what the chatbot can do)
- **PRODUCT** → RAG Responder (retrieves and answers product questions)
- **RETURNS** → RAG Responder (retrieves warranty/return info)
- **UNKNOWN** → Escalation Agent (suggests contacting support)

## Workflow Architecture

```
User Query
    ↓
[Classifier Node]
    ↓ (routes based on category)
    ├→ GREETING/FAREWELL → [Greeting Agent] → Response
    ├→ HELP → [Help Agent] → Response
    ├→ PRODUCT/RETURNS → [RAG Responder] → Response
    └→ UNKNOWN → [Escalation Agent] → Response
```

## Configuration

Edit `config.py` to customize:

```python
NUM_PRODUCTS = 260              # Number of products to generate
CHUNK_SIZE = 800                # Text chunk size for embeddings
EMBEDDING_MODEL_NAME = "text-embedding-004"  # Google embedding model
RETRIEVAL_TOP_K = 4             # Number of docs to retrieve
API_HOST = "127.0.0.1"
API_PORT = 8000
```

## Dependencies

- **FastAPI**: REST API framework
- **Uvicorn**: ASGI server
- **ChromaDB**: Vector database for embeddings
- **LangChain**: LLM and embedding integrations
- **Google Generative AI**: Gemini API integration
- **python-dotenv**: Environment variable loading

## Fallback Mechanisms

The application includes graceful fallbacks:

- **Embeddings**: Uses dummy hash-based embeddings if Google embeddings unavailable
- **Chat Model**: Falls back to template-based responses if Gemini unavailable
- **ChromaDB**: Works with in-memory store if persistence fails
- **LangGraph**: Uses internal `SimpleLangGraph` if langgraph package not available

## Troubleshooting

### Server won't start
- Check `.env` file has `GOOGLE_API_KEY` set
- Verify dependencies installed: `pip install -r requirements.txt`
- Check port 8000 is not in use: `lsof -i :8000`

### No responses from chatbot
- Check ChromaDB initialized: Look for `chroma_db/` directory
- Verify Chroma output in startup logs contains "documents stored"
- Check API key is valid

### Slow responses
- First startup is slower due to product generation and embedding creation
- Subsequent requests use cached embeddings from ChromaDB

## Example Response

```json
{
  "response": "We have several great smartwatches! Here are some options:\n\n**TechGear SmartWatch Pro X** - ₹15,999\nFeatures: Heart rate, GPS, 7-day battery, Water resistant 50m\nWarranty: 1 year standard\n\n**NovaTek SmartWatch Elite** - ₹12,499\nFeatures: Sleep tracking, NFC, Water resistant\nWarranty: 1 year standard\n\nFor more details or to purchase, visit our store or contact support@techgear.com"
}
```

## Support

- **Email**: support@techgear.com
- **Hours**: Mon-Sat, 9AM-6PM IST
- **Return Policy**: 7-day no-questions-asked. Refund in 5-7 business days.

---

**Built with ❤️ using LangChain, ChromaDB, and FastAPI**
