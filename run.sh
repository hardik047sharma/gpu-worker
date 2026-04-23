#!/bin/bash
set -e

echo "=== LTX-2.3 Video Generation API ==="

pip install -r requirements.txt --break-system-packages -q 2>/dev/null

echo ""
echo "ComfyUI expected at: ${COMFYUI_HOST:-127.0.0.1}:${COMFYUI_PORT:-8188}"
echo "Output dir: ${COMFYUI_OUTPUT_DIR:-/root/ComfyUI/output}"
echo ""
echo "Endpoints:"
echo "  POST /generate          - Generate video"
echo "  GET  /download/<path>   - Download generated video"
echo "  GET  /health            - Health + GPU stats"
echo "  GET  /queue             - ComfyUI queue status"
echo "  POST /cancel/<id>       - Cancel a generation"
echo "  GET  /docs              - Swagger UI"
echo ""

uvicorn main:app --host 0.0.0.0 --port 8000
