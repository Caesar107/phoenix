#!/usr/bin/env bash
set -euo pipefail
exec ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -p ${CLOUD_SSH_PORT:-1024} "$@" root@8.130.155.172
