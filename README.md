# Pars IT Local AI Chatbot

Pars IT Local AI Chatbot is a local-first chatbot platform built with FastAPI, Ollama, FAISS, and SQLite. It runs fully on your machine, supports custom knowledge via RAG, exposes a clean API, and includes a simple local UI for chat and training.

## What It Does

- Runs local Ollama models without requiring a cloud provider
- Supports model switching per chat request
- Stores custom knowledge in a local FAISS vector database
- Persists chat history in SQLite by session
- Includes a simple rule-based workflow endpoint
- Supports standard chat, streaming chat, and WebSocket chat
- Lets you train and reset the knowledge base from the browser UI

## Tech Stack

- Backend: FastAPI
- LLM runtime: Ollama
- Vector database: FAISS
- Memory store: SQLite
- Dependency management: Poetry

## Default Models

- Default chat model: `qwen2.5:0.5b`
- Default embedding model: `nomic-embed-text`

`qwen2.5:0.5b` is the default because it is a strong lightweight option for local use. Ollama currently lists it at about 398 MB, which makes it a faster starter model on modest hardware than larger defaults such as `mistral`. Source: [Ollama qwen2.5 library](https://ollama.com/library/qwen2.5)

## Project Structure

```text
backend/
├── app/
│   ├── main.py
│   ├── cli.py
│   ├── routes/
│   │   ├── chat.py
│   │   ├── train.py
│   │   ├── workflow.py
│   ├── services/
│   │   ├── llm_service.py
│   │   ├── memory_service.py
│   │   ├── rag_service.py
│   │   ├── workflow_engine.py
│   ├── models/
│   │   ├── schemas.py
│   ├── utils/
│   │   ├── config.py
│   │   ├── text.py
├── data/
├── vector_store/
├── pyproject.toml
├── poetry.lock
frontend/
```

## Quick Start

1. Install Poetry if needed:

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

2. Install dependencies:

```bash
cd backend
poetry install
```

3. Copy environment defaults if you want to customize them:

```bash
cp .env.example .env
```

4. Start Ollama and pull the required local models:

```bash
ollama serve
ollama pull qwen2.5:0.5b
ollama pull nomic-embed-text
```

5. Start the API:

```bash
cd backend
poetry run start
```

6. Open the local UI:

`http://localhost:8000`

## Common Commands

Install dependencies:

```bash
cd backend
poetry install
```

Run the app:

```bash
cd backend
poetry run start
```

Run a quick compile check:

```bash
cd backend
poetry run python -m compileall app
```

## API Overview

### `POST /chat`

Send a chat message to a local Ollama model. Supports:

- custom `model`
- `session_id`
- optional `system_prompt`
- RAG retrieval from the local vector store

Example:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What do you know about Pars IT?",
    "model": "qwen2.5:0.5b",
    "session_id": "demo-user"
  }'
```

Example response:

```json
{
  "response": "Pars IT ...",
  "model": "qwen2.5:0.5b",
  "sources": [],
  "session_id": "demo-user",
  "elapsed_ms": 842
}
```

### `GET /chat/models`

Returns the Ollama models currently available on the local machine.

### `POST /chat/stream`

Streams response tokens over server-sent events.

### `WS /chat/ws/{session_id}`

WebSocket chat for live token streaming by session.

### `POST /train`

Adds custom knowledge to the local vector database.

Form fields:

- `text`: the content to store
- `source`: a label for where the content came from

Example:

```bash
curl -X POST http://localhost:8000/train \
  -F 'text=Parsit AI is a local-first chatbot platform.' \
  -F 'source=product_overview'
```

### `POST /train/reset`

Clears the FAISS index and training metadata.

Example:

```bash
curl -X POST http://localhost:8000/train/reset
```

### `POST /workflow`

Runs the lightweight workflow engine for simple local automations such as:

- `send email`
- `generate report`

Example:

```bash
curl -X POST http://localhost:8000/workflow \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Generate report for today'\''s conversations",
    "metadata": {
      "report_name": "daily-summary.txt"
    }
  }'
```

## UI Features

The browser UI includes:

- local chat
- model selection
- response timing after each answer
- text-based knowledge training
- knowledge-base reset button

## Data Storage

- Chat memory: `backend/data/chat_memory.db`
- Vector index: `backend/vector_store/faiss.index`
- Vector metadata: `backend/vector_store/metadata.json`

These are local runtime files and are not intended to be committed.

## Missing Model Errors

If you choose a model that is not installed in Ollama, the app returns a friendly message telling you to install it locally first.

Example:

```bash
ollama pull qwen2.5:0.5b
```

You can also install any other supported Ollama model and then select it in the UI or pass it in the API request.

## Development Notes

- The system does not fine-tune or retrain the base model
- Custom knowledge is added through RAG, not model training
- Embeddings are generated locally through Ollama
- The architecture is intentionally lightweight and modular

## License

Copyright © ParsIT.nl. All rights reserved.

This project is proprietary unless ParsIT.nl explicitly publishes it under a separate license.
