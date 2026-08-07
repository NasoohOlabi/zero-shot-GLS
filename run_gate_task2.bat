@echo off
cd /d D:\Master\code\stego\zero-shot-GLS
"C:\Users\ASUS\.local\bin\claude.exe" -p "Read gate_task_2.md in this repository and carry out exactly what it specifies. Follow it precisely, including the commit instructions and the final report format." --dangerously-skip-permissions > D:\Master\code\stego\zero-shot-GLS\gate_task_2.log 2>&1
echo CLAUDE_EXIT=%ERRORLEVEL%>> D:\Master\code\stego\zero-shot-GLS\gate_task_2.log
echo DONE_MARKER>> D:\Master\code\stego\zero-shot-GLS\gate_task_2.log
