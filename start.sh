#!/usr/bin/env bash
set -e

uvicorn api.main:app --host 127.0.0.1 --port 8000 &

python - <<'EOF'
import time, urllib.request
for _ in range(40):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1) as r:
            if r.status == 200:
                break
    except Exception:
        time.sleep(0.5)
EOF

exec streamlit run app/streamlit_app.py --server.port=7860 --server.address=0.0.0.0 --server.headless=true
