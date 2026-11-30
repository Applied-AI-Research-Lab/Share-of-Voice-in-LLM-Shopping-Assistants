import hashlib
import json
import os
import sqlite3
import time
import urllib.request

BASE_URL = "http://localhost:11434"
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "cache.sqlite3")
FAST_MODEL = "glm-5.3-flash:cloud"


def _hash_key(*parts: str) -> str:
    return hashlib.sha1("||".join(parts).encode()).hexdigest()


def cached_chat(model: str, messages: list, *, temperature: float = 0.0,
                cache_path: str = CACHE_PATH, use_cache: bool = True,
                **kw) -> str:
    key = _hash_key(model, str(temperature), str(messages))
    if use_cache:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        con = sqlite3.connect(cache_path)
        con.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        row = con.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        con.close()
        if row is not None:
            return row[0]
    val = chat(model, messages, temperature=temperature, **kw)
    if use_cache:
        con = sqlite3.connect(cache_path)
        con.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, val))
        con.commit()
        con.close()
    return val


def chat(model: str, messages: list, *, temperature: float = 0.0,
         num_ctx: int = 4096, timeout: int = 180, retries: int = 4,
         think: bool = False) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
    }
    data = json.dumps(payload).encode()
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                f"{BASE_URL}/api/chat", data=data,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read())
            return out.get("message", {}).get("content", "").strip()
        except Exception as exc:
            last_err = exc
            wait = min(2 ** attempt, 30)
            time.sleep(wait)
    raise RuntimeError(f"chat failed after {retries} attempts: {last_err}")


def chat_json(model: str, messages: list, **kw) -> dict | list | None:
    import re
    text = chat(model, messages, **kw)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0] or [-1])
    if start < 0:
        return None
    for end in range(len(text) - 1, start, -1):
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            continue
    return None
