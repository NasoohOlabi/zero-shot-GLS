@echo off
set "PATH=C:\Users\ASUS\.lmstudio\extensions\backends\vendor\win-llama-cuda12-vendor-v2;C:\Users\ASUS\.lmstudio\extensions\backends\llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.24.0;%PATH%"
cd /d D:\Master\code\stego\zero-shot-GLS
llama-server.exe --model C:\Users\ASUS\.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf --port 8090 --host 0.0.0.0 -ngl 999 > llama_server_8090.out.log 2> llama_server_8090.err.log
