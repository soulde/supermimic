#!/usr/bin/env bash
set -euo pipefail
# Keep the model process on loopback; expose only this host's Tailscale IPv4.
exec /usr/bin/socat \
  TCP4-LISTEN:8080,bind=100.85.223.50,reuseaddr,fork,range=100.64.0.0/10 \
  TCP4:127.0.0.1:8080
