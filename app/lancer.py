"""Lance FastAPI puis Streamlit ; ferme uniquement les processus créés ici."""

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def port_occupe(port):
    with socket.socket() as connection:
        return connection.connect_ex(("127.0.0.1", port)) == 0


def main():
    parser = argparse.ArgumentParser(description="PharmaSupply AI locale : API et interface")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--verifier", action="store_true")
    args = parser.parse_args()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]), PYTHONUTF8="1",
               PHARMASUPPLY_API_URL=f"http://127.0.0.1:{args.api_port}")
    if args.verifier:
        checks = subprocess.run([sys.executable, str(ROOT / "app/verifier_release.py")], cwd=ROOT, env=env)
        if checks.returncode:
            return checks.returncode
    children = []
    try:
        if not port_occupe(args.api_port):
            children.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "pharmasupply.application.api:app",
                "--host", "127.0.0.1", "--port", str(args.api_port), "--no-access-log"], cwd=ROOT, env=env))
        for _ in range(120):
            try:
                response = requests.get(env["PHARMASUPPLY_API_URL"] + "/health", timeout=1)
                if response.ok and response.json().get("service") == "PharmaSupply AI":
                    break
                raise RuntimeError("Le port API est occupé par un autre service.")
            except requests.ConnectionError:
                time.sleep(.5)
        else:
            raise RuntimeError("FastAPI n'a pas démarré.")
        if port_occupe(args.port):
            print(f"Interface déjà accessible sur http://127.0.0.1:{args.port}", flush=True)
            if children:
                children[0].wait()
            return 0
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app/streamlit_app.py"),
            "--server.address", "127.0.0.1", "--server.port", str(args.port), "--server.headless", "true",
            "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env)
        children.append(ui)
        return ui.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        for process in reversed(children):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
