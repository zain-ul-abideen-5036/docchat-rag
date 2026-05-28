"""
server.py — Pure Python HTTP server
Uses only stdlib: http.server, json, os, pathlib, tempfile, shutil
No FastAPI. No Flask. No pip install needed for this file.
"""

import json
import os
import sys
import tempfile
import shutil
import traceback
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

# Load .env manually (no python-dotenv needed)
def load_env():
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())

load_env()

# Import our modules
sys.path.insert(0, str(Path(__file__).parent))
from store  import get_all_sources, count_chunks, delete_source, search
from ingest import ingest_file
from rag    import ask


# ── CORS + JSON helpers ────────────────────────────────────────────────────────
def json_response(handler, data: dict, status: int = 200):
    body = json.dumps(data).encode()
    handler.send_response(status)
    handler.send_header("Content-Type",   "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin",  "*")
    handler.send_header("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.end_headers()
    handler.wfile.write(body)


def error_response(handler, message: str, status: int = 500):
    json_response(handler, {"error": message}, status)


def read_body(handler) -> bytes:
    length = int(handler.headers.get("Content-Length", 0))
    return handler.rfile.read(length) if length else b""


# ── Multipart form parser (for file upload) ────────────────────────────────────
def parse_multipart(handler) -> tuple:
    """
    Very simple multipart/form-data parser.
    Returns (filename, file_bytes) or raises ValueError.
    """
    content_type = handler.headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type:
        raise ValueError("Expected multipart/form-data")

    boundary = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            boundary = part[9:].strip().encode()
            break

    if not boundary:
        raise ValueError("No boundary found in Content-Type")

    body       = read_body(handler)
    delimiter  = b"--" + boundary
    parts      = body.split(delimiter)
    filename   = None
    file_bytes = None

    for part in parts:
        if b"Content-Disposition" not in part:
            continue
        if b"\r\n\r\n" not in part:
            continue
        header_section, _, content = part.partition(b"\r\n\r\n")
        content = content.rstrip(b"\r\n--")
        header_str = header_section.decode("utf-8", errors="ignore")

        if 'filename="' in header_str:
            start    = header_str.index('filename="') + 10
            end      = header_str.index('"', start)
            filename = header_str[start:end]
            file_bytes = content

    if not filename or file_bytes is None:
        raise ValueError("No file found in upload")

    return filename, file_bytes


# ── Request handler ────────────────────────────────────────────────────────────
class DocChatHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        # Clean server log — only show errors
        if "500" in str(args) or "404" in str(args):
            print(f"  [{args[1]}] {self.path}")

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path   = parsed.path

        if path == "/" or path == "/app":
            self._serve_html()

        elif path == "/api/health":
            json_response(self, {"status": "ok", "version": "2.0"})

        elif path == "/api/status":
            sources = get_all_sources()
            api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")
            model   = "gpt-4o-mini" if os.getenv("OPENAI_API_KEY") else \
                      "llama3-70b-8192 (Groq)" if os.getenv("GROQ_API_KEY") else "not configured"
            json_response(self, {
                "sources":        sources,
                "document_count": len(sources),
                "chunk_count":    count_chunks(),
                "model":          model,
                "api_configured": bool(api_key),
                "has_documents":  bool(sources),
            })

        else:
            error_response(self, "Not found", 404)

    def do_POST(self):
        path = urlparse(self.path).path

        if path == "/api/upload":
            self._handle_upload()

        elif path == "/api/ask":
            self._handle_ask()

        else:
            error_response(self, "Not found", 404)

    def do_DELETE(self):
        path = urlparse(self.path).path
        if path.startswith("/api/documents/"):
            filename = path[len("/api/documents/"):]
            try:
                delete_source(filename)
                json_response(self, {"success": True, "deleted": filename})
            except Exception as e:
                error_response(self, str(e))
        else:
            error_response(self, "Not found", 404)

    # ── Upload handler ─────────────────────────────────────────────────────────
    def _handle_upload(self):
        try:
            filename, file_bytes = parse_multipart(self)
            ext = Path(filename).suffix.lower()
            if ext not in (".pdf", ".txt", ".md"):
                error_response(self,
                    f"Unsupported file type '{ext}'. Use .pdf or .txt", 400)
                return

            # Write to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            try:
                logs = []
                stats = ingest_file(tmp_path, filename=filename, log=logs.append)
                json_response(self, {"success": True, "stats": stats, "logs": logs})
            finally:
                os.unlink(tmp_path)

        except Exception as e:
            traceback.print_exc()
            error_response(self, str(e))

    # ── Ask handler ────────────────────────────────────────────────────────────
    def _handle_ask(self):
        try:
            body    = read_body(self)
            payload = json.loads(body)
            question      = payload.get("question", "").strip()
            history       = payload.get("history", [])
            top_k         = int(payload.get("top_k", 5))
            source_filter = payload.get("source_filter") or None

            if not question:
                error_response(self, "question is required", 400)
                return

            result = ask(question, history=history, top_k=top_k,
                         source_filter=source_filter)
            json_response(self, result)

        except ValueError as e:
            # ValueError carries a human-readable API error message
            print(f"  [ask] {e}")
            json_response(self, {
                "answer":  f"Error: {e}",
                "sources": [],
                "chunks":  [],
                "model":   "error",
            })
        except Exception as e:
            traceback.print_exc()
            json_response(self, {
                "answer":  f"Server error: {e}",
                "sources": [],
                "chunks":  [],
                "model":   "error",
            })

    # ── Serve the frontend HTML ────────────────────────────────────────────────
    def _serve_html(self):
        html_path = Path(__file__).parent / "app.html"
        if not html_path.exists():
            error_response(self, "app.html not found", 404)
            return
        content = html_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type",   "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    PORT = int(os.getenv("PORT", 8000))
    print()
    print("=" * 52)
    print("  DocChat RAG  —  v2.0")
    print("=" * 52)
    print(f"  Open in browser:  http://localhost:{PORT}")
    print(f"  Press Ctrl+C to stop")
    print("=" * 52)

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key:
        print()
        print("  WARNING: No API key found in .env")
        print("  Add OPENAI_API_KEY or GROQ_API_KEY to .env")
    else:
        model = "OpenAI (gpt-4o-mini)" if os.getenv("OPENAI_API_KEY") else "Groq (llama3-70b)"
        print(f"  Model: {model}")
    print()

    server = HTTPServer(("0.0.0.0", PORT), DocChatHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped.")
