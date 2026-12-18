import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

key = os.getenv("XAI_API_KEY")
model = os.getenv("XAI_MODEL", "grok-4.7")

if not key:
    raise SystemExit("Missing XAI_API_KEY in .env")


def _public_error(error, secret):
    message = getattr(error, "message", None) or str(error)
    body = getattr(error, "body", None)
    if body is not None and not isinstance(body, str):
        body = json.dumps(body, default=str)
    text = message if not body else f"{message} | body: {body}"
    if secret:
        text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+", r"\1[REDACTED]", text)
    text = re.sub(r"\b(?:sk|xai)-[A-Za-z0-9_\-]{8,}", "[REDACTED]", text)
    return text[:2000]


client = OpenAI(
    api_key=key,
    base_url="https://api.x.ai/v1",
    timeout=45.0,
    max_retries=1,
)

try:
    response = client.responses.create(
        model=model,
        input="What is 2 + 2?",
    )
    answer = response.output_text or ""
    print(answer)

    if not re.search(r"(?<!\d)4(?!\d)", answer):
        print("API responded, but the answer did not contain 4.")
        raise SystemExit(1)

    print("BLACKBOX ONLINE")

except Exception as error:
    print("API connection failed.")
    print("Error type:", type(error).__name__)
    print("HTTP status:", getattr(error, "status_code", None))
    print("Model:", model)
    print("API error:", _public_error(error, key))
    raise SystemExit(1)
