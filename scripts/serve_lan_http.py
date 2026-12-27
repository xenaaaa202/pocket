#!/usr/bin/env python3
# Serve the POCKET PWA + CA profile over LAN HTTP for Slice 5 setup.
#
# Stages symlinks from artifacts/ into web/model/ (git-ignored), then serves
# web/ over plain HTTP. .mobileconfig is served as
# application/x-apple-aspen-config so iOS Safari triggers the profile
# installation dialog instead of a raw file download (which fails on iOS 12).
#
# Run:
#   ./scripts/serve_lan_http.py [PORT]
# Default port: 8000
#
# URL: http://<lan-ip>:<PORT>/
import http.server
import os
import socketserver
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ARTIFACTS = ROOT / "artifacts"
HOST = "0.0.0.0"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000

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
print(f"Serving {WEB} at http://{HOST}:{PORT}/")

os.chdir(WEB)

handler = http.server.SimpleHTTPRequestHandler
handler.extensions_map[".mobileconfig"] = "application/x-apple-aspen-config"
handler.extensions_map[".crt"] = "application/x-x509-ca-cert"
handler.extensions_map[".pem"] = "application/x-pem-file"

class ReuseTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


with ReuseTCPServer((HOST, PORT), handler) as httpd:
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HTTP server")
        httpd.shutdown()
