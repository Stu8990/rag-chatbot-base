# RAG Chatbot Base

A production-ready RAG (Retrieval-Augmented Generation) chatbot template built with **SOLID principles** and clean architecture.

## Features

- **SOLID Architecture**: Clean separation of concerns with dependency injection
- **Multiple LLM Providers**: OpenAI and Groq support out of the box
- **Vector Search**: ChromaDB for semantic document retrieval
- **WhatsApp Integration**: Twilio webhook support for WhatsApp messaging
- **FastAPI**: Modern async API with automatic OpenAPI documentation
- **Docker Ready**: Multi-stage Dockerfile and docker-compose included
- **CI/CD**: GitHub Actions workflow for linting and testing

## Quick Start

### 1. Clone and Setup

```bash
git clone <repo-url>
cd rag-chatbot-base
cp .env.example .env
```

### 2. Configure Environment

Edit `.env` with your API keys:

```env
LLM_PROVIDER=groq
LLM_GROQ_API_KEY=your_groq_api_key
# Or for OpenAI:
# LLM_PROVIDER=openai
# LLM_OPENAI_API_KEY=your_openai_key
```

### 3. Install and Run

```bash
make install
make run
```

The API will be available at http://localhost:8000

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/chat` | POST | Send a chat message |
| `/api/documents/index` | POST | Index documents |
| `/api/documents/stats` | GET | Get indexing stats |
| `/api/documents` | DELETE | Clear all documents |
| `/api/webhook/twilio` | POST | Twilio webhook |

### Chat Example

```bash
# Index documents first
curl -X POST http://localhost:8000/api/documents/index

# Send a chat message
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is this project about?"}'
```

## Project Structure

```
rag-chatbot-base/
├── src/
│   ├── core/                    # Interfaces and models
│   │   ├── interfaces/          # Abstract base classes
│   │   └── models/              # Data transfer objects
│   ├── infrastructure/          # Concrete implementations
│   │   ├── embedders/           # Embedding providers
│   │   ├── vector_stores/       # Vector databases
│   │   ├── llm_providers/       # LLM integrations
│   │   ├── loaders/             # Document loaders
│   │   └── messaging/           # Message providers
│   ├── services/                # Business logic
│   ├── api/                     # FastAPI routes
│   ├── config.py                # Settings management
│   ├── container.py             # Dependency injection
│   └── main.py                  # Application entry
├── data/
│   ├── documents/               # Documents to index
│   └── chroma/                  # Vector DB storage
├── tests/                       # Test suite
├── Dockerfile
├── docker-compose.yml
└── Makefile
```

## SOLID Principles Applied

| Principle | Implementation |
|-----------|----------------|
| **S**ingle Responsibility | Each class has one job (RAGService, ChatService, etc.) |
| **O**pen/Closed | Add new providers without modifying existing code |
| **L**iskov Substitution | Any Embedder/VectorStore/LLM implementation is interchangeable |
| **I**nterface Segregation | Small, focused interfaces (Embedder, VectorStore, LLM) |
| **D**ependency Inversion | Services depend on abstractions, not concrete implementations |

## Configuration

Settings are organized by section:

- `APP_*` - Application settings (debug, host, port)
- `LLM_*` - LLM provider settings (provider, model, api keys)
- `VECTOR_*` - Vector DB settings (collection, persist dir)
- `RAG_*` - RAG pipeline settings (chunk size, top_k)
- `TWILIO_*` - Messaging settings (account, token, number)

See `.env.example` for all available options.

## Development

```bash
# Install with dev dependencies
make install

# Run linting
make lint

# Format code
make format

# Run tests
make test

# Start dev server
make run
```

## Docker

```bash
# Build image
make docker-build

# Run with docker-compose
make docker-up

# Stop
make docker-down
```

## WhatsApp Integration

1. Create a Twilio account and configure WhatsApp sandbox
2. Add Twilio credentials to `.env`
3. Expose your server with ngrok: `ngrok http 8000`
4. Configure webhook URL in Twilio: `https://your-ngrok-url/api/webhook/twilio`
5. Send a message to your Twilio WhatsApp number

## Extending

### Add a New LLM Provider

1. Create `src/infrastructure/llm_providers/my_provider.py`
2. Implement the `LanguageModel` interface
3. Add to `src/container.py` factory

### Add a New Vector Store

1. Create `src/infrastructure/vector_stores/my_store.py`
2. Implement the `VectorStore` interface
3. Add to container factory

## License

MIT
