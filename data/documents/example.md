# RAG Chatbot Base

This is an example document for testing the RAG (Retrieval-Augmented Generation) chatbot.

## About This Project

The RAG Chatbot Base is a template project designed with SOLID principles and clean architecture. It provides a foundation for building intelligent chatbots that can answer questions based on your documents.

## Key Features

- **Document Indexing**: Upload and index your documents (Markdown, Text)
- **Semantic Search**: Find relevant content using vector embeddings
- **LLM Integration**: Generate responses using OpenAI or Groq
- **WhatsApp Support**: Integrate with Twilio for WhatsApp messaging
- **API Endpoints**: RESTful API for chat and document management

## Architecture

The project follows a layered architecture:

1. **Core Layer**: Interfaces and data models
2. **Infrastructure Layer**: Concrete implementations
3. **Services Layer**: Business logic
4. **API Layer**: HTTP endpoints

## Getting Started

1. Clone the repository
2. Copy `.env.example` to `.env`
3. Configure your API keys
4. Run `make install`
5. Start the server with `make run`

## Testing

You can test the chatbot by:

1. Indexing this document via POST /api/documents/index
2. Asking questions via POST /api/chat
3. Or connecting via WhatsApp using Twilio

## Support

For questions or issues, please open a GitHub issue.
