#!/usr/bin/env bash
#
# Run on either machine (with tunnel up if remote). Exercises model discovery,
# a plain completion, and a structured tool call.
set -euo pipefail

if [[ -z "${LOCAL_LLM_API_KEY:-}" ]]; then
  echo "ERROR: LOCAL_LLM_API_KEY is not set." >&2
  exit 1
fi

BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL="${MODEL:-qwen35-27b-awq}"

echo "=== /v1/models ==="
curl -sf "$BASE_URL/models" \
  -H "Authorization: Bearer $LOCAL_LLM_API_KEY" | python3 -m json.tool

echo
echo "=== plain completion ==="
curl -sf "$BASE_URL/chat/completions" \
  -H "Authorization: Bearer $LOCAL_LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    "max_tokens": 16
  }' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['choices'][0]['message']['content'])"

echo
echo "=== tool call test ==="
curl -sf "$BASE_URL/chat/completions" \
  -H "Authorization: Bearer $LOCAL_LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [{"role": "user", "content": "What is the weather in Raleigh? Use the provided tool."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto",
    "max_tokens": 256
  }' | python3 -c "
import sys, json
r = json.load(sys.stdin)
m = r['choices'][0]['message']
tc = m.get('tool_calls')
if tc:
    print('STRUCTURED TOOL CALL OK:', tc[0]['function']['name'], tc[0]['function']['arguments'])
else:
    print('FAIL - no tool_calls in response. Message content:')
    print(m.get('content'))
"
