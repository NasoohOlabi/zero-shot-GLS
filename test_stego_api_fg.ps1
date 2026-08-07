Set-Location "D:\Master\code\stego\zero-shot-GLS"
$p = Start-Process -FilePath ".venv\Scripts\python.exe" `
  -ArgumentList "scripts\stego_api_server.py --host 0.0.0.0 --port 9000 --server-url http://127.0.0.1:8090 --server-model Qwen3.5-9B-Q4_K_M.gguf" `
  -RedirectStandardOutput "stego_api_server_test.out.log" `
  -RedirectStandardError "stego_api_server_test.err.log" `
  -WindowStyle Hidden -PassThru
Start-Sleep -Seconds 6
Write-Output "HasExited: $($p.HasExited)"
if ($p.HasExited) { Write-Output "ExitCode: $($p.ExitCode)" }
