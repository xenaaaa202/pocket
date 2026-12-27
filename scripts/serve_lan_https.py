#!/usr/bin/env python3
# Serve the POCKET PWA over LAN HTTPS for Slice 5 (Service Worker + offline tests).
#
# Stages symlinks from artifacts/ into web/model/ (git-ignored), then serves
# web/ over TLS using certs/pocket_server.crt + pocket_server.key (signed by
# certs/pocket_ca.crt). The iPhone 6 must trust pocket_ca.crt via an iOS
# configuration profile before Safari will accept the secure context.
#
# Run:
#   ./scripts/serve_lan_https.py [PORT]
# Default port: 8443
#
# URL: https://<lan-ip>:<PORT>/
import http.server
import os
import socketserver
import ssl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ARTIFACTS = ROOT / "artifacts"
CERTS = ROOT / "certs"
HOST = "0.0.0.0"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8443

for name in ["pocket.bin", "config.json", "tokenizer.json"]:
    src = ARTIFACTS / name
    if not src.exists():
        print(f"error: missing {src} (pack the model first)", file=sys.stderr)
        sys.exit(1)

MODEL_DIR = WEB / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
for name in ["pocket.bin", "config.json", "tokenizer.json"]:
    src = ARTIFACTS / name
    link = MODEL_DIR / name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(src)

print(f"Staged model artifacts in {MODEL_DIR} (symlinks into artifacts/)")
print(f"Serving {WEB} at https://{HOST}:{PORT}/")

os.chdir(WEB)

ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(
    certfile=str(CERTS / "pocket_server.crt"),
    keyfile=str(CERTS / "pocket_server.key"),
)

class ReuseTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


class PocketHTTPSHandler(http.server.SimpleHTTPRequestHandler):
    def guess_type(self, path):
        if str(path).lower().endswith(".bin"):
            return "application/octet-stream"
        return super().guess_type(path)

    def end_headers(self):
        route = self.path.split("?", 1)[0]
        if route == "/model/pocket.bin":
            self.send_header(
                "Content-Disposition", 'attachment; filename="pocket.bin"'
            )
        super().end_headers()


with ReuseTCPServer((HOST, PORT), PocketHTTPSHandler) as httpd:
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HTTPS server")
        httpd.shutdown()
