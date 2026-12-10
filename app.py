import os
import subprocess
import sys
import time
import urllib.request

try:
    import spaces

    @spaces.GPU
    def _register_zerogpu():
        pass
except ImportError:
    pass


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["API_URL"] = "http://127.0.0.1:8000"

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"],
        env=env,
    )

    for _ in range(40):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.5)

    try:
        ui_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app/streamlit_app.py",
                "--server.port=7860",
                "--server.address=0.0.0.0",
                "--server.headless=true",
            ],
            env=env,
            check=False,
        )
        sys.exit(ui_proc.returncode)
    finally:
        api_proc.terminate()


if __name__ == "__main__":
    main()