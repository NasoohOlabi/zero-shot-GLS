@echo off
cd /d D:\Master\code\stego\zero-shot-GLS
.venv\Scripts\python.exe scripts\stego_api_server.py --host 0.0.0.0 --port 9000 --server-url http://127.0.0.1:8090 --server-model Qwen3.5-9B-Q4_K_M.gguf > stego_api_server.out.log 2> stego_api_server.err.log
