"""
store.py — SQLite vector store + vocabulary persistence
Stores chunks, embeddings, and the TF-IDF vocabulary so query
embeddings always match the dimension of stored chunk embeddings.
"""

import sqlite3
import json
import numpy as np
from pathlib import Path

DB_PATH = Path(__file__).parent / "docchat.db"


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all tables if they do not exist."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id          TEXT PRIMARY KEY,
                source      TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text        TEXT NOT NULL,
                embedding   TEXT NOT NULL
            )
        """)
        # Stores the TF-IDF vocabulary so queries use identical dimensions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vocab_store (
                id    INTEGER PRIMARY KEY CHECK (id = 1),
                vocab TEXT NOT NULL,
                df    TEXT NOT NULL,
                n     INTEGER NOT NULL
            )
        """)
        conn.commit()


def upsert_chunk(chunk_id: str, source: str, index: int,
                 text: str, embedding: list):
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?)",
            (chunk_id, source, index, text, json.dumps(embedding))
        )
        conn.commit()


def save_vocab(vocab: dict, df: dict, n: int):
    """Persist TF-IDF vocabulary so queries can reuse it."""
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO vocab_store (id, vocab, df, n) VALUES (1,?,?,?)",
            (json.dumps(vocab), json.dumps(df), n)
        )
        conn.commit()


def load_vocab():
    """
    Return (vocab, df, n) if a vocabulary has been saved, else None.
    Called by embed_texts() when embedding a query (not during ingestion).
    """
    with _connect() as conn:
        row = conn.execute(
            "SELECT vocab, df, n FROM vocab_store WHERE id = 1"
        ).fetchone()
    if row is None:
        return None
    return json.loads(row["vocab"]), json.loads(row["df"]), row["n"]


def delete_source(source: str):
    with _connect() as conn:
        conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
        conn.commit()


def get_all_sources() -> list:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT source FROM chunks ORDER BY source"
        ).fetchall()
    return [r["source"] for r in rows]


def count_chunks() -> int:
    with _connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def search(query_embedding: list, top_k: int = 5,
           source_filter: str = None) -> list:
    """
    Find top_k most similar chunks using cosine similarity.
    Skips any stored chunk whose embedding dimension does not match
    the query — prevents the shape-mismatch crash entirely.
    """
    with _connect() as conn:
        if source_filter:
            rows = conn.execute(
                "SELECT source, chunk_index, text, embedding "
                "FROM chunks WHERE source = ?",
                (source_filter,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT source, chunk_index, text, embedding FROM chunks"
            ).fetchall()

    if not rows:
        return []

    q      = np.array(query_embedding, dtype=np.float32)
    q_norm = q / (np.linalg.norm(q) + 1e-10)
    q_dim  = q_norm.shape[0]

    results = []
    skipped = 0

    for row in rows:
        emb = np.array(json.loads(row["embedding"]), dtype=np.float32)

        # ── Dimension guard ───────────────────────────────────────────
        # If this chunk was embedded with a different vocabulary size
        # (e.g. a previous upload), skip it gracefully instead of crashing.
        if emb.shape[0] != q_dim:
            skipped += 1
            continue

        emb_norm   = emb / (np.linalg.norm(emb) + 1e-10)
        similarity = float(np.dot(q_norm, emb_norm))

        results.append({
            "text":        row["text"],
            "source":      row["source"],
            "chunk_index": row["chunk_index"],
            "relevance":   round(max(similarity, 0.0) * 100, 1),
        })

    if skipped:
        print(f"  [store] skipped {skipped} chunks with mismatched dimensions "
              f"— re-upload those documents to fix permanently.")

    results.sort(key=lambda x: x["relevance"], reverse=True)
    return results[:top_k]


# Initialise on import
init_db()
