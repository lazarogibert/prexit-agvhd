import os

os.environ["GRADIO_SSR_MODE"] = "false"

import asyncio
import subprocess
import sys
import time
import urllib.request

try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import httpx
import websockets
from fastapi import Request, WebSocket
from fastapi.responses import Response


def _zerogpu_register():
    return "ok"


if spaces is not None:
    _zerogpu_register = spaces.GPU(_zerogpu_register)


def _wait_for_health(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)


CSS = """
html, body, gradio-app, .gradio-container, .main, .wrap {
    margin: 0 !important;
    padding: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
    height: 100% !important;
    overflow: hidden !important;
}
footer { display: none !important; }
#prexit-frame {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    bottom: 0 !important;
    width: 100% !important;
    height: 100% !important;
    border: none !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 99999 !important;
    background: #F4F7FA !important;
}
"""

with gr.Blocks() as demo:
    gr.HTML(
        '<iframe id="prexit-frame" src="/streamlit/" allow="clipboard-read; clipboard-write"></iframe>'
    )
    with gr.Row(visible=False):
        btn = gr.Button("Init")
        out = gr.Textbox()
        btn.click(fn=_zerogpu_register, outputs=out)


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["API_URL"] = "http://127.0.0.1:8000"

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"],
        env=env,
    )

    st_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/streamlit_app.py",
            "--server.port=8501",
            "--server.address=127.0.0.1",
            "--server.baseUrlPath=/streamlit",
            "--server.headless=true",
            "--server.enableCORS=false",
            "--server.enableXsrfProtection=false",
        ],
        env=env,
    )

    _wait_for_health("http://127.0.0.1:8000/health")
    _wait_for_health("http://127.0.0.1:8501/streamlit/_stcore/health")

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        css=CSS,
        prevent_thread_lock=True,
    )

    http_client = httpx.AsyncClient(base_url="http://127.0.0.1:8501", timeout=60.0)
    skip_headers = {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "x-frame-options",
        "content-security-policy",
    }

    async def proxy_ws(websocket: WebSocket):
        query = websocket.url.query
        target = f"ws://127.0.0.1:8501{websocket.url.path}" + (f"?{query}" if query else "")
        subprotocols = websocket.scope.get("subprotocols") or []

        try:
            async with websockets.connect(
                target,
                subprotocols=subprotocols if subprotocols else None,
                max_size=None,
            ) as ws_up:
                await websocket.accept(subprotocol=ws_up.subprotocol)

                async def client_to_up():
                    while True:
                        msg = await websocket.receive()
                        if msg["type"] == "websocket.disconnect":
                            break
                        if msg.get("bytes") is not None:
                            await ws_up.send(msg["bytes"])
                        elif msg.get("text") is not None:
                            await ws_up.send(msg["text"])

                async def up_to_client():
                    async for data in ws_up:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(data)

                t1 = asyncio.create_task(client_to_up())
                t2 = asyncio.create_task(up_to_client())
                _, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
        except Exception:
            try:
                await websocket.close()
            except Exception:
                pass

    async def proxy_http(request: Request):
        query = request.url.query
        target_path = request.url.path + (f"?{query}" if query else "")
        headers = {k: v for k, v in request.headers.items() if k.lower() not in skip_headers}
        body = await request.body()

        resp = await http_client.request(
            method=request.method,
            url=target_path,
            headers=headers,
            content=body,
            follow_redirects=False,
        )
        resp_headers = {k: v for k, v in resp.headers.items() if k.lower() not in skip_headers}
        return Response(content=resp.content, status_code=resp.status_code, headers=resp_headers)

    demo.app.add_api_websocket_route("/streamlit/{path:path}", proxy_ws)
    demo.app.add_api_route(
        "/streamlit",
        proxy_http,
        methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"],
    )
    demo.app.add_api_route(
        "/streamlit/{path:path}",
        proxy_http,
        methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"],
    )
    proxy_routes = demo.app.router.routes[-3:]
    demo.app.router.routes = proxy_routes + demo.app.router.routes[:-3]

    try:
        while api_proc.poll() is None and st_proc.poll() is None:
            time.sleep(1)
    finally:
        api_proc.terminate()
        st_proc.terminate()


if __name__ == "__main__":
    main()