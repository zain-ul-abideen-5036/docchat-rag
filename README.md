<div align="center">

<br/>

```
██████╗  ██████╗  ██████╗ ██████╗██╗  ██╗ █████╗ ████████╗
██╔══██╗██╔═══██╗██╔════╝██╔════╝██║  ██║██╔══██╗╚══██╔══╝
██║  ██║██║   ██║██║     ██║     ███████║███████║   ██║
██║  ██║██║   ██║██║     ██║     ██╔══██║██╔══██║   ██║
██████╔╝╚██████╔╝╚██████╗╚██████╗██║  ██║██║  ██║   ██║
╚═════╝  ╚═════╝  ╚═════╝ ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝
```

# DocChat — RAG Document Assistant

**An intelligent document Q&A system powered by Retrieval-Augmented Generation.**  
Upload any PDF or text file and ask questions. Every answer is grounded in your documents.

<br/>

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Groq](https://img.shields.io/badge/Groq-Free_API-F55036?style=flat-square&logo=groq&logoColor=white)](https://console.groq.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-Compatible-412991?style=flat-square&logo=openai&logoColor=white)](https://openai.com)
[![Railway](https://img.shields.io/badge/Deploy-Railway-0B0D0E?style=flat-square&logo=railway&logoColor=white)](https://railway.app)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

<br/>

</div>

---

## Overview

DocChat is a full-stack Retrieval-Augmented Generation (RAG) application built entirely on Python's standard library — no heavy frameworks, no complex installation. Upload a PDF or text document, and the system chunks it, embeds each chunk, stores it in a local SQLite vector database, and answers questions by retrieving the most relevant context before calling an LLM.

**No hallucinations.** The AI is instructed to answer only from the retrieved document content and to explicitly state which document each answer comes from.

---

## Architecture


---

## Features

- **Zero-dependency frontend** — single `app.html` file, no npm, no build step
- **Lightweight backend** — pure Python `http.server`, no FastAPI or Flask required
- **Portable vector store** — SQLite + NumPy, no ChromaDB installation
- **Dual provider support** — Groq (free) or OpenAI, auto-detected from environment
- **Source transparency** — every answer shows which document chunks were retrieved
- **Document filtering** — restrict questions to a specific uploaded file
- **Conversation history** — multi-turn chat with context from prior messages
- **One-command startup** — `python server.py` or double-click `start.bat`

---

## Project Structure

```
docchat-v2/
├── server.py          Pure Python HTTP server — all API routes
├── ingest.py          Document extraction, chunking, embedding pipeline
├── store.py           SQLite vector store with cosine similarity search
├── rag.py             RAG pipeline — context injection and LLM call
├── app.html           Complete frontend UI (single file, no build step)
├── start.sh           One-click start for macOS / Linux
├── start.bat          One-click start for Windows
├── .env.example       Environment variable template
└── .gitignore         Excludes secrets, database, cache files
```

---

## Quick Start

### Prerequisites

- Python 3.9 or later
- A free API key from [Groq](https://console.groq.com) or a paid key from [OpenAI](https://openai.com)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/docchat-rag.git
cd docchat-rag

# 2. Create your environment file
cp .env.example .env
```

Open `.env` and add your API key:

```env
# Free option — get key at https://console.groq.com
GROQ_API_KEY=your-groq-key-here

# Paid option — higher quality embeddings
# OPENAI_API_KEY=sk-your-openai-key-here
```

```bash
# 3. Start the server
python server.py
```

Open **http://localhost:8000** in your browser.

**Windows users:** double-click `start.bat` — it handles everything automatically.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check — returns `{"status": "ok"}` |
| `GET` | `/api/status` | Document list, chunk count, model name |
| `POST` | `/api/upload` | Upload and ingest a PDF or TXT file |
| `POST` | `/api/ask` | Ask a question against ingested documents |
| `DELETE` | `/api/documents/{name}` | Remove a document from the vector store |

### Example Request

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?", "top_k": 5}'
```

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | One of the two | Free tier. Uses `llama-3.1-8b-instant` for chat |
| `OPENAI_API_KEY` | One of the two | Paid. Uses `gpt-4o-mini` and `text-embedding-3-small` |
| `PORT` | Optional | Server port — defaults to `8000` |

---

## Deployment

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for full instructions covering Railway, Render, and Fly.io.

**Quick summary:**

```bash
# Railway (recommended)
railway login
railway init
railway up
# Set GROQ_API_KEY in the Railway dashboard Variables tab
```

---

## Technical Notes

**Groq vs OpenAI embeddings**

Groq does not provide an embeddings API. When `GROQ_API_KEY` is set, the system uses a local TF-IDF vector representation. The vocabulary is built during ingestion and persisted to SQLite so query embeddings always use the same dimensions as stored chunk embeddings. When `OPENAI_API_KEY` is set, the system uses `text-embedding-3-small` for higher-quality semantic search.

**Chunk size**

Default chunk size is 600 characters with 80-character overlap. Adjust `CHUNK_SIZE` and `CHUNK_OVERLAP` in `ingest.py`. Re-ingest documents after changing these values.

---

## License

MIT License — free to use, modify, and deploy for personal or commercial projects.

---

## Author

Built as a portfolio project demonstrating full-stack AI engineering with RAG architecture.
