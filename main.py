
import os
import threading
import webbrowser
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv
from kiteconnect import KiteConnect

# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("KITE_API_KEY")
API_SECRET = os.getenv("KITE_API_SECRET")

HOST = "127.0.0.1"
PORT = 8000

TOKEN_FILE = BASE_DIR / ".kite_token"

if not API_KEY or not API_SECRET:
    raise ValueError(
        "KITE_API_KEY or KITE_API_SECRET missing in .env"
    )

kite = KiteConnect(api_key=API_KEY)

# -------------------------------------------------
# CALLBACK SERVER
# -------------------------------------------------

request_token_received = threading.Event()
captured_token = {"value": None, "error": None}


class KiteCallbackHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        params = parse_qs(urlparse(self.path).query)

        token = params.get("request_token", [None])[0]
        status = params.get("status", [None])[0]

        if status == "success" and token:
            captured_token["value"] = token

            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()

            self.wfile.write(
                b"""
                <html>
                <body style="font-family:Arial;text-align:center;
                margin-top:100px;">
                <h2>Kite Login Successful</h2>
                <p>Request token received.</p>
                <p>You can close this browser window.</p>
                </body>
                </html>
                """
            )

        else:
            captured_token["error"] = (
                params.get("message", ["Login failed"])[0]
            )

            self.send_response(400)
            self.send_header("Content-Type", "text/html")
            self.end_headers()

            self.wfile.write(
                b"<h2>Kite login failed. Return to PowerShell.</h2>"
            )

        request_token_received.set()

    def log_message(self, format, *args):
        pass


# -------------------------------------------------
# MAIN AUTHENTICATION
# -------------------------------------------------

def main():

    print("\n================================")
    print(" KITE CONNECT AUTHENTICATION")
    print("================================")

    server = HTTPServer(
        (HOST, PORT),
        KiteCallbackHandler
    )

    server.timeout = 1

    def serve():
        while not request_token_received.is_set():
            server.handle_request()

    server_thread = threading.Thread(
        target=serve,
        daemon=True
    )
    server_thread.start()

    print("\nLocal callback server started.")
    print(f"Listening on http://{HOST}:{PORT}")

    login_url = kite.login_url()

    print("\nOpening Kite login page...")
    print(login_url)

    webbrowser.open(login_url)

    print("\nComplete Zerodha login and PIN/2FA.")
    print("Waiting for Kite callback...")

    try:
        while not request_token_received.wait(timeout=1):
            pass

    finally:
        server.server_close()

    if captured_token["error"]:
        raise RuntimeError(captured_token["error"])

    request_token = captured_token["value"]

    print("\nRequest token received successfully.")

    # Exchange request token for access token
    print("Generating Kite access token...")

    session = kite.generate_session(
        request_token,
        api_secret=API_SECRET
    )

    access_token = session["access_token"]
    kite.set_access_token(access_token)

    # Store access token locally
    TOKEN_FILE.write_text(access_token, encoding="utf-8")

    # Verify connection
    profile = kite.profile()

    print("\n================================")
    print(" KITE CONNECTION SUCCESSFUL")
    print("================================")

    print("User ID:", profile.get("user_id"))
    print("Broker:", profile.get("broker"))
    print("Access token saved locally.")
    print("\nAuthentication completed.")

    print("\nThis application does not place orders.")


if __name__ == "__main__":
    main()
