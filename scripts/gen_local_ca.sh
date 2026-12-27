#!/usr/bin/env bash
# Generate a local CA + server TLS cert for POCKET Slice 5.
#
# Outputs:
#   certs/pocket_ca.key      - CA private key (keep offline)
#   certs/pocket_ca.crt      - CA certificate (install on iPhone 6)
#   certs/pocket_ca.mobileconfig - iOS configuration profile wrapping the CA cert
#   certs/pocket_ca.srl      - CA serial file
#   certs/pocket_server.key  - server private key
#   certs/pocket_server.csr  - server signing request
#   certs/pocket_server.crt  - server certificate (signed by CA, SAN for 192.168.1.241)
#
# The server cert SAN includes DNS:localhost and IP:<LAN_IP> so the iPhone
# can reach the LAN server by IP without secure-context errors.
#
# Usage: ./scripts/gen_local_ca.sh [LAN_IP]
# Default LAN_IP: $LAN_IP if set, otherwise 192.168.1.241.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/.."
CERT_DIR="$ROOT/certs"
LAN_IP="${1:-${LAN_IP:-192.168.1.241}}"
CA_SUBJ="/CN=POCKET Local CA/O=POCKET/C=US"
SERVER_SUBJ="/CN=$LAN_IP/O=POCKET/C=US"
CA_DAYS=3650
SERVER_DAYS=825

mkdir -p "$CERT_DIR"

echo "[gen_local_ca] generating CA key + cert..."
openssl genrsa -out "$CERT_DIR/pocket_ca.key" 4096 2>/dev/null
openssl req -x509 -new -nodes \
    -key "$CERT_DIR/pocket_ca.key" \
    -sha256 -days "$CA_DAYS" \
    -out "$CERT_DIR/pocket_ca.crt" \
    -subj "$CA_SUBJ"

echo "[gen_local_ca] generating server key + CSR + cert..."
openssl genrsa -out "$CERT_DIR/pocket_server.key" 2048 2>/dev/null

EXT_FILE="$(mktemp)"
cat > "$EXT_FILE" <<EOF
[req]
distinguished_name = req_distinguished_name
req_extensions = v3_req
prompt = no
[req_distinguished_name]
CN = $LAN_IP
[v3_req]
subjectAltName = @alt_names
[alt_names]
DNS.1 = localhost
IP.1 = $LAN_IP
EOF

openssl req -new \
    -key "$CERT_DIR/pocket_server.key" \
    -out "$CERT_DIR/pocket_server.csr" \
    -config "$EXT_FILE"

openssl x509 -req \
    -in "$CERT_DIR/pocket_server.csr" \
    -CA "$CERT_DIR/pocket_ca.crt" \
    -CAkey "$CERT_DIR/pocket_ca.key" \
    -CAcreateserial -out "$CERT_DIR/pocket_server.crt" \
    -days "$SERVER_DAYS" -sha256 \
    -extensions v3_req -extfile "$EXT_FILE"

rm -f "$EXT_FILE"

echo "[gen_local_ca] verifying cert chain..."
openssl verify -CAfile "$CERT_DIR/pocket_ca.crt" "$CERT_DIR/pocket_server.crt"

echo "[gen_local_ca] writing iOS CA profile..."
python3 - "$CERT_DIR" "$LAN_IP" <<'PY'
import plistlib
import ssl
import sys
from pathlib import Path

cert_dir = Path(sys.argv[1])
lan_ip = sys.argv[2]
ca_pem = (cert_dir / "pocket_ca.crt").read_text()
ca_der = ssl.PEM_cert_to_DER_cert(ca_pem)
profile = {
    "PayloadContent": [
        {
            "PayloadCertificateFileName": "POCKET Local CA",
            "PayloadContent": ca_der,
            "PayloadDescription": "Adds a root certificate for POCKET local LAN HTTPS",
            "PayloadDisplayName": "POCKET Local CA",
            "PayloadIdentifier": "com.pocket.localca",
            "PayloadOrganization": "POCKET",
            "PayloadType": "com.apple.security.root",
            "PayloadUUID": "00000000-0000-0000-0000-000000000001",
            "PayloadVersion": 1,
        }
    ],
    "PayloadDescription": (
        "Trusts POCKET Local CA on this iPhone so Safari accepts "
        f"https://{lan_ip}:8443/"
    ),
    "PayloadDisplayName": "POCKET Local CA Profile",
    "PayloadIdentifier": "com.pocket.localca.profile",
    "PayloadOrganization": "POCKET",
    "PayloadRemovalDisallowed": False,
    "PayloadType": "Configuration",
    "PayloadUUID": "00000000-0000-0000-0000-000000000002",
    "PayloadVersion": 1,
}
with (cert_dir / "pocket_ca.mobileconfig").open("wb") as f:
    plistlib.dump(profile, f)
PY

echo "[gen_local_ca] SAN check:"
openssl x509 -in "$CERT_DIR/pocket_server.crt" -noout -text \
    | grep -A1 "Subject Alternative Name" || true

echo "[gen_local_ca] done:"
ls -la "$CERT_DIR"
