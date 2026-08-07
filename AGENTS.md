# zero-shot-GLS (live ZLG service)

This is the **live** Zero-shot GLS service checkout on the ASUS GPU host.

- Canonical path: `D:\Master\code\stego\zero-shot-GLS`
- Sibling workspace: `D:\Master\code\stego` (also hosts `stego-side-wing`, etc.)
- API: `http://127.0.0.1:9000` (`scripts/stego_api_server.py`)
- Backend: `llama-server` on `http://127.0.0.1:8090` (`start_llama.bat`)

Do **not** use the old path `D:\Master\code\zero-shot\zero-shot-GLS`. Upstream
paper reference / vendored codec for local imports lives in sibling
`tmp_zero_shot_gls_official`, not here.

Start:

```powershell
.\start_llama.bat
.\start_stego_api.bat
Invoke-RestMethod http://127.0.0.1:9000/health
```

Protocol details: workspace root `STEGO_API_SERVER.md`. Comparison runners:
`stego-side-wing` with `--server-url http://127.0.0.1:9000`.
