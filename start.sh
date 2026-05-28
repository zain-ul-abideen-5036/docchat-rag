#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  DocChat — Start Script (Mac / Linux)
#  Just double-click this file or run: bash start.sh
# ─────────────────────────────────────────────────────────────

set -e

# Check Python
if ! command -v python3 &> /dev/null; then
  echo ""
  echo "  ERROR: Python 3 is not installed."
  echo "  Download it from: https://www.python.org/downloads/"
  echo ""
  exit 1
fi

echo ""
echo "  DocChat RAG — Starting..."
echo ""

# Check .env file
if [ ! -f ".env" ]; then
  if [ -f ".env.example" ]; then
    cp .env.example .env
    echo "  Created .env from .env.example"
    echo ""
    echo "  ACTION NEEDED:"
    echo "  Open .env and add your API key, then run this script again."
    echo ""
    echo "  Get a free key at: https://console.groq.com"
    echo ""
    exit 1
  fi
fi

# Check pip packages
echo "  Checking required packages..."
python3 -c "import pypdf" 2>/dev/null || pip3 install pypdf --quiet --break-system-packages
python3 -c "import numpy"  2>/dev/null || pip3 install numpy  --quiet --break-system-packages

echo "  All packages ready."
echo ""
echo "  ┌─────────────────────────────────────┐"
echo "  │  Open in browser:                   │"
echo "  │  http://localhost:8000              │"
echo "  │                                     │"
echo "  │  Press Ctrl+C to stop               │"
echo "  └─────────────────────────────────────┘"
echo ""

python3 server.py
