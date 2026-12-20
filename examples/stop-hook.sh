#!/bin/bash
# Example stop hook: flush KV slots to the cold (SSD) tier once, then stop the engine.
# Call this instead of killing the engine directly, and from your shutdown script.
# Adapt PROXY_URL / ENGINE_STOP_CMD to your setup.

PROXY_URL="${PROXY_URL:-http://127.0.0.1:8000}"

# 1) save the hot slot, then move all warm (RAM) slots to the cold (SSD) tier.
#    If the proxy is not running this silently does nothing.
curl -s -m 300 -X POST -H 'content-type: application/json' -d '{}' \
  "$PROXY_URL/v1/slots/archive" || true

# 2) stop your inference engine here, for example:
#    systemctl stop my-llama-server
#    pkill -f "strata" ; pkill -f "llama-server"

echo "archived KV slots (if the proxy was up)"
