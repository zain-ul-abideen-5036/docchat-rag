@echo off
REM ─────────────────────────────────────────────────────────────
REM  DocChat — Start Script (Windows)
REM  Double-click this file to start the app
REM ─────────────────────────────────────────────────────────────

echo.
echo   DocChat RAG — Starting...
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo   ERROR: Python is not installed.
    echo   Download it from: https://www.python.org/downloads/
    echo   Make sure to check "Add Python to PATH" during install.
    echo.
    pause
    exit /b 1
)

REM Check .env file
if not exist ".env" (
    if exist ".env.example" (
        copy .env.example .env >nul
        echo   Created .env from .env.example
        echo.
        echo   ACTION NEEDED:
        echo   Open .env with Notepad and add your API key.
        echo   Then double-click start.bat again.
        echo.
        echo   Get a free key at: https://console.groq.com
        echo.
        pause
        exit /b 1
    )
)

REM Install packages if needed
echo   Checking required packages...
python -c "import pypdf" 2>nul || pip install pypdf --quiet
python -c "import numpy"  2>nul || pip install numpy  --quiet

echo   All packages ready.
echo.
echo   Open in browser: http://localhost:8000
echo   Press Ctrl+C to stop the server.
echo.

python server.py

pause
