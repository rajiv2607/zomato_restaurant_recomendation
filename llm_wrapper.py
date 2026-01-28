import os
import json
from typing import List, Dict, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
from openai import OpenAI


def load_client(api_key_path: str = "OPENAI_API_KEY.txt") -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and os.path.exists(api_key_path):
        with open(api_key_path) as f:
            api_key = f.read().strip()
    if not api_key:
        raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY or create OPENAI_API_KEY.txt")
    return OpenAI(api_key=api_key)


@retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(4))
def chat_completion(client: OpenAI, messages: List[Dict], model: str = "gpt-4.1-mini", json_format: bool = False) -> Optional[str]:
    if json_format:
        # Ask model to return a JSON object only
        messages = messages.copy()
        messages.insert(0, {"role": "system", "content": "Return ONLY valid JSON. Do not include explanations or extra text."})
        resp = client.chat.completions.create(model=model, messages=messages, response_format={"type": "json_object"}, temperature=0)
        # The SDK may return a message content that is JSON string
        content = resp.choices[0].message.content
        if isinstance(content, str):
            try:
                return json.loads(content)
            except Exception:
                return content
        return content
    else:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0)
        return resp.choices[0].message.content


@retry(wait=wait_random_exponential(min=1, max=6), stop=stop_after_attempt(3))
def moderation_check(client: OpenAI, text: str, model: str = "omni-moderation-latest") -> bool:
    resp = client.moderations.create(model=model, input=text)
    try:
        return bool(resp.results[0].flagged)
    except Exception:
        return False
