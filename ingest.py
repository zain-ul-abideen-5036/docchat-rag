"""
ingest.py — Document ingestion pipeline
PDF/TXT → text → chunks → embeddings → SQLite store
Uses only: pypdf (pre-installed), requests (pre-installed), stdlib
"""

import os
import hashlib
import json
import re
import math
import requests
from pathlib import Path
from collections import Counter

import pypdf
from store import upsert_chunk, delete_source, save_vocab, load_vocab

# ── Config ────────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 600   # characters per chunk
CHUNK_OVERLAP = 80    # overlap between chunks


# ── Text extraction ───────────────────────────────────────────────────────────
def extract_text(filepath: str) -> str:
    ext = Path(filepath).suffix.lower()
    if ext == ".pdf":
        reader = pypdf.PdfReader(filepath)
        pages  = [p.extract_text() or "" for p in reader.pages]
        return "\n\n".join(pages)
    elif ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ── Chunking ──────────────────────────────────────────────────────────────────
def split_chunks(text: str) -> list:
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start : start + CHUNK_SIZE].strip()
        if len(chunk) > 40:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ── Tokenizer (shared by ingest and query) ────────────────────────────────────
def tokenize(text: str) -> list:
    return re.findall(r'\b[a-z]{2,}\b', text.lower())


# ── TF-IDF embedding using a FIXED saved vocabulary ──────────────────────────
def embed_with_vocab(texts: list, vocab: dict, df: dict, N: int) -> list:
    """
    Embed a list of texts using a pre-built vocabulary.
    vocab: {word: index}
    df:    {word: document_frequency}
    N:     total number of documents used to build vocab
    """
    V = len(vocab)

    def tfidf_vector(tokens):
        tf   = Counter(tokens)
        vec  = [0.0] * V
        denom = max(len(tokens), 1)
        for word, count in tf.items():
            if word in vocab:
                idf = math.log((N + 1) / (df.get(word, 0) + 1))
                vec[vocab[word]] = (count / denom) * idf
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    return [tfidf_vector(tokenize(t)) for t in texts]


def build_vocab(chunks: list) -> tuple:
    """Build vocab and document-frequency from a list of chunks."""
    tokenized = [tokenize(c) for c in chunks]
    all_words = []
    for tokens in tokenized:
        all_words.extend(tokens)
    vocab = {word: i for i, word in enumerate(sorted(set(all_words)))}

    df = Counter()
    for tokens in tokenized:
        for word in set(tokens):
            df[word] += 1

    return vocab, dict(df), len(chunks)


# ── Embedding dispatcher ──────────────────────────────────────────────────────
def embed_texts(texts: list, save_vocab_data: bool = False) -> list:
    """
    Generate embeddings for a list of texts.
    - OpenAI key: uses text-embedding-3-small API (fixed 1536-dim vectors)
    - Groq key:   uses local TF-IDF with SAVED vocabulary (consistent dimensions)
    save_vocab_data: if True, also saves vocab to DB (call during ingestion only)
    """
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")
    is_groq = bool(os.getenv("GROQ_API_KEY")) and not os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "No API key found. Add OPENAI_API_KEY or GROQ_API_KEY to your .env file."
        )

    if is_groq:
        # Load existing vocab from DB (if any) so query embeddings
        # use the same dimensions as stored chunk embeddings
        existing = load_vocab()

        if save_vocab_data or existing is None:
            # Building vocab fresh from these texts (ingestion phase)
            vocab, df, N = build_vocab(texts)
            save_vocab(vocab, df, N)
        else:
            vocab, df, N = existing

        return embed_with_vocab(texts, vocab, df, N)

    # ── OpenAI embeddings ─────────────────────────────────────────────
    url     = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    all_embeddings = []
    for i in range(0, len(texts), 20):
        batch = texts[i : i + 20]
        resp  = requests.post(url, headers=headers, json={
            "model": "text-embedding-3-small",
            "input": batch,
        }, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        for item in sorted(data["data"], key=lambda x: x["index"]):
            all_embeddings.append(item["embedding"])
    return all_embeddings


# ── Main ingestion ────────────────────────────────────────────────────────────
def ingest_file(filepath: str, filename: str = None, log=print) -> dict:
    fname = filename or Path(filepath).name
    log(f"Reading {fname}...")

    text   = extract_text(filepath)
    chunks = split_chunks(text)
    log(f"Split into {len(chunks)} chunks. Generating embeddings...")

    # Pass save_vocab_data=True so the vocabulary is stored during ingestion
    embeddings = embed_texts(chunks, save_vocab_data=True)
    log(f"Storing in vector database...")

    file_id = hashlib.md5(fname.encode()).hexdigest()[:8]
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        upsert_chunk(
            chunk_id  = f"{file_id}_c{i}",
            source    = fname,
            index     = i,
            text      = chunk,
            embedding = emb,
        )

    log(f"Done! {len(chunks)} chunks stored for '{fname}'.")
    return {"filename": fname, "chunks": len(chunks), "characters": len(text)}
