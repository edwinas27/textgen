"""Start the app and check its HTTP endpoint on any GitHub Actions runner OS."""

import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


LOG_PATH = Path("app.log")
URL = "http://127.0.0.1:7860"
STARTUP_TIMEOUT_SECONDS = 60


def show_logs():
    if LOG_PATH.exists():
        print(LOG_PATH.read_text(encoding="utf-8", errors="replace"))


def main():
    with LOG_PATH.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "server.py",
                "--cpu",
                "--listen-host",
                "127.0.0.1",
                "--listen-port",
                "7860",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        try:
            while time.monotonic() < deadline:
                exit_code = process.poll()
                if exit_code is not None:
                    print(f"Error: Application exited unexpectedly (exit code {exit_code}).")
                    show_logs()
                    return 1

                try:
                    with urlopen(URL, timeout=2) as response:
                        if 200 <= response.status < 400:
                            print("Success: Application is responding on port 7860.")
                            return 0
                except (OSError, URLError):
                    pass

                time.sleep(2)

            print(f"Error: Timed out waiting for the application at {URL}.")
            show_logs()
            return 1
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
