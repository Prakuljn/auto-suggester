#!/bin/bash

echo "Starting AI Auto-Complete Server..."
echo ""
echo "This will start the WebSocket server on port 8000"
echo "Open index.html in your browser to use the frontend"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

cd "$(dirname "$0")"
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload
