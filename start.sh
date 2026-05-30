#!/bin/bash
# ============================================================
# Financial RAG Platform — Startup Script
# Launches FastAPI backend and Streamlit frontend concurrently
# ============================================================

set -e

echo "========================================"
echo " Financial RAG Platform"
echo " Starting services..."
echo "========================================"

# Start FastAPI in background
echo "[1/2] Starting FastAPI backend on port ${BACKEND_PORT:-8000}..."
uvicorn backend.main:app \
    --host ${BACKEND_HOST:-0.0.0.0} \
    --port ${BACKEND_PORT:-8000} \
    --workers 1 \
    --log-level info &

FASTAPI_PID=$!

# Wait for FastAPI to be ready
echo "Waiting for FastAPI to be ready..."
for i in $(seq 1 30); do
    if curl -sf http://localhost:${BACKEND_PORT:-8000}/health > /dev/null 2>&1; then
        echo "FastAPI is ready!"
        break
    fi
    sleep 2
done

# Start Streamlit in foreground
echo "[2/2] Starting Streamlit frontend on port ${FRONTEND_PORT:-8501}..."
streamlit run frontend/streamlit_app.py \
    --server.port ${FRONTEND_PORT:-8501} \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false &

STREAMLIT_PID=$!

echo "========================================"
echo " Services started successfully!"
echo " FastAPI:   http://localhost:${BACKEND_PORT:-8000}"
echo " Streamlit: http://localhost:${FRONTEND_PORT:-8501}"
echo " API Docs:  http://localhost:${BACKEND_PORT:-8000}/docs"
echo "========================================"

# Handle shutdown
trap "echo 'Shutting down...'; kill $FASTAPI_PID $STREAMLIT_PID 2>/dev/null; exit 0" SIGINT SIGTERM

# Wait for either process to exit
wait -n $FASTAPI_PID $STREAMLIT_PID
EXIT_CODE=$?

# If one exits, kill the other
kill $FASTAPI_PID $STREAMLIT_PID 2>/dev/null
exit $EXIT_CODE
