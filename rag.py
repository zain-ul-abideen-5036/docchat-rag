"""
rag.py — Retrieval + generation pipeline
Fixed: single system message (Groq requirement), updated model name,
redirect-safe POST, full error logging.
"""

import os
import json
import requests
from store import search
from ingest import embed_texts


SYSTEM_PROMPT = """You are a precise document assistant.

Answer ONLY using the context provided below from the user's documents.

Rules:
- If the answer is not in the context, say exactly:
  "I could not find that information in the uploaded documents."
- Always state which document your answer comes from.
- Be clear and concise. Use bullet points for multi-part answers.
- Never invent facts not present in the provided context.
"""

# Groq supported chat models (as of 2025)
# llama3-70b-8192 was deprecated — use llama3-8b-8192 or llama-3.1-8b-instant
GROQ_MODEL  = "llama-3.1-8b-instant"
OPENAI_MODEL = "gpt-4o-mini"


def get_llm_config():
    """Return (api_key, url, model) for whichever provider is configured."""
    if os.getenv("OPENAI_API_KEY"):
        return (
            os.getenv("OPENAI_API_KEY"),
            "https://api.openai.com/v1/chat/completions",
            OPENAI_MODEL,
        )
    elif os.getenv("GROQ_API_KEY"):
        return (
            os.getenv("GROQ_API_KEY"),
            "https://api.groq.com/openai/v1/chat/completions",
            GROQ_MODEL,
        )
    else:
        raise ValueError(
            "No API key found. Add OPENAI_API_KEY or GROQ_API_KEY to your .env file."
        )


def ask(question: str, history: list = None,
        top_k: int = 5, source_filter: str = None) -> dict:
    """
    Full RAG pipeline:
      1. Embed question (same vocab as stored chunks)
      2. Retrieve top-k similar chunks from SQLite
      3. Build ONE system message (Groq rule: no consecutive system msgs)
      4. Call LLM and return grounded answer
    """

    # ── 1. Embed question ─────────────────────────────────────────────
    q_emb = embed_texts([question], save_vocab_data=False)[0]

    # ── 2. Retrieve chunks ────────────────────────────────────────────
    chunks = search(q_emb, top_k=top_k, source_filter=source_filter)

    if not chunks:
        return {
            "answer":  "No documents uploaded yet, or no relevant content found. "
                       "Please upload a PDF or text file first.",
            "sources": [],
            "chunks":  [],
            "model":   "none",
        }

    # ── 3. Build context and single system message ────────────────────
    context = "\n\n---\n\n".join(
        f"[Source {i+1} — {c['source']}]\n{c['text']}"
        for i, c in enumerate(chunks)
    )

    # Groq only allows ONE system message, and it must be first.
    # Combine instructions + context into a single string.
    system_content = (
        SYSTEM_PROMPT.strip()
        + "\n\n"
        + "DOCUMENT CONTEXT (answer only from this):\n\n"
        + context
    )

    messages = [{"role": "system", "content": system_content}]

    # Add conversation history — only user/assistant turns
    if history:
        for msg in history[-6:]:
            if isinstance(msg, dict) and msg.get("role") in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})

    # Current question is always last
    messages.append({"role": "user", "content": question})

    # ── 4. Call LLM ───────────────────────────────────────────────────
    api_key, url, model = get_llm_config()

    payload = {
        "model":       model,
        "messages":    messages,
        "temperature": 0.1,
        "max_tokens":  1200,
    }

    try:
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
            },
            data=json.dumps(payload),   # use data= not json= to avoid re-encoding issues
            timeout=60,
            allow_redirects=False,      # never follow redirects — POST must stay POST
        )
    except requests.exceptions.Timeout:
        raise ValueError("The AI API timed out. Please try again.")
    except requests.exceptions.ConnectionError:
        raise ValueError("Cannot reach the AI API. Check your internet connection.")

    # Log the full error if the API rejects the request
    if not resp.ok:
        try:
            err = resp.json()
            msg = err.get("error", {}).get("message", resp.text)
        except Exception:
            msg = resp.text
        raise ValueError(f"API error {resp.status_code}: {msg}")

    answer  = resp.json()["choices"][0]["message"]["content"]
    sources = list({c["source"] for c in chunks})

    return {
        "answer":  answer,
        "sources": sources,
        "chunks":  chunks,
        "model":   model,
    }
