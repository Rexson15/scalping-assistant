import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic
from urllib.parse import parse_qs, urlparse

from kiteconnect import KiteConnect

from kite_client import api_key
from settings import TOKEN_PATH


HOST = "127.0.0.1"
PORT = 8000
CALLBACK_TIMEOUT_SECONDS = 300


def main() -> None:
    secret = os.getenv("KITE_API_SECRET", "").strip()
    if not secret:
        raise RuntimeError("KITE_API_SECRET is missing from this project's .env")

    client = KiteConnect(api_key=api_key())
    received = threading.Event()
    result: dict[str, str] = {}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = parse_qs(urlparse(self.path).query)
            request_token = query.get("request_token", [""])[0]
            status = query.get("status", [""])[0]
            if status == "success" and request_token:
                result["request_token"] = request_token
                body = b"<h2>Kite login received. You may close this tab.</h2>"
                self.send_response(200)
            else:
                result["error"] = query.get("message", ["Kite login failed"])[0]
                body = b"<h2>Kite login failed. Return to the terminal.</h2>"
                self.send_response(400)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
            received.set()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer((HOST, PORT), CallbackHandler)
    server.timeout = 1
    deadline = monotonic() + CALLBACK_TIMEOUT_SECONDS
    print(f"Waiting for Kite callback at http://{HOST}:{PORT}/")
    login_url = client.login_url()
    print(login_url)
    webbrowser.open(login_url)
    try:
        while not received.is_set() and monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()

    if not received.is_set():
        raise TimeoutError("Kite login callback timed out after five minutes")
    if "error" in result:
        raise RuntimeError(result["error"])
    session = client.generate_session(
        result["request_token"],
        api_secret=secret,
    )
    access_token = session["access_token"]
    client.set_access_token(access_token)
    profile = client.profile()
    TOKEN_PATH.write_text(access_token, encoding="utf-8")
    print(
        f"Authenticated Kite user {profile.get('user_id', '(unknown)')}; "
        "token saved locally."
    )
    print("This project is paper-only and does not place orders.")


if __name__ == "__main__":
    main()
