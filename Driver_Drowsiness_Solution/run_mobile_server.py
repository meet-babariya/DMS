"""
Simple HTTPS server to serve mobile_dms.html to your phone.

Usage:
    python serve_mobile.py

Then open https://<your-laptop-ip>:8443 on your phone browser.
Both devices must be on the same WiFi / hotspot.

The self-signed cert will show a warning — just tap "Advanced" → "Proceed".
"""

import http.server
import ssl
import os
import sys
import socket
import subprocess


def get_local_ip():
    """Get the local IP address of this machine."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"


def generate_self_signed_cert():
    """Generate a self-signed SSL certificate for local HTTPS."""
    cert_file = "local_cert.pem"
    key_file = "local_key.pem"

    if os.path.exists(cert_file) and os.path.exists(key_file):
        return cert_file, key_file

    print("Generating self-signed SSL certificate...")
    try:
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", key_file, "-out", cert_file,
            "-days", "365", "-nodes",
            "-subj", "/CN=localhost"
        ], check=True, capture_output=True)
        print(f"Certificate generated: {cert_file}, {key_file}")
    except FileNotFoundError:
        # OpenSSL not in PATH, generate using Python
        print("OpenSSL not found. Generating cert with Python...")
        try:
            from cryptography import x509
            from cryptography.x509.oid import NameOID
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import rsa
            import datetime

            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            
            subject = issuer = x509.Name([
                x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
            ])

            cert = (
                x509.CertificateBuilder()
                .subject_name(subject)
                .issuer_name(issuer)
                .public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(datetime.datetime.utcnow())
                .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=365))
                .sign(key, hashes.SHA256())
            )

            with open(key_file, "wb") as f:
                f.write(key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.TraditionalOpenSSL,
                    serialization.NoEncryption()
                ))
            with open(cert_file, "wb") as f:
                f.write(cert.public_bytes(serialization.Encoding.PEM))
                
            print(f"Certificate generated: {cert_file}, {key_file}")
        except ImportError:
            print("\n" + "="*60)
            print("ERROR: Cannot generate SSL certificate.")
            print("Install cryptography: pip install cryptography")
            print("OR install OpenSSL and add to PATH.")
            print("="*60)
            sys.exit(1)

    return cert_file, key_file


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler that serves files with correct MIME types."""
    
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        '.mjs': 'application/javascript',
        '.wasm': 'application/wasm',
    }

    def log_message(self, format, *args):
        # Only log actual page requests, not assets
        if '.html' in str(args[0]) or 'GET / ' in str(args[0]):
            super().log_message(format, *args)


def main():
    port = 8443
    local_ip = get_local_ip()

    # Change to the project directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    cert_file, key_file = generate_self_signed_cert()

    server = http.server.HTTPServer(('0.0.0.0', port), QuietHandler)

    # Wrap with SSL
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_file, key_file)
    server.socket = context.wrap_socket(server.socket, server_side=True)

    print()
    print("=" * 56)
    print("  STAY SHARP - Mobile DMS Server")
    print("=" * 56)
    print()
    print("  Open this URL on your PHONE browser:")
    print()
    print(f"    >>  https://{local_ip}:{port}/mobile_dms.html")
    print()
    print("  NOTE: Your phone will show a security warning.")
    print("     Tap 'Advanced' -> 'Proceed' to continue.")
    print()
    print("  TIP: Both devices must be on the SAME WiFi/hotspot.")
    print()
    print("=" * 56)
    print("  Press Ctrl+C to stop the server.")
    print("=" * 56)
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.shutdown()


if __name__ == '__main__':
    main()
