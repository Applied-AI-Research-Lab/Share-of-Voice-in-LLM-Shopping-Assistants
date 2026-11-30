import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ollama_cloud import chat

CACHE = os.path.abspath(os.path.join(HERE, "..", "results", "cache_v2.sqlite3"))
_LOCK = threading.Lock()


def _con():
    con = sqlite3.connect(CACHE, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, model TEXT, "
                "run_tag TEXT, attempt INTEGER, v TEXT, ts TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts TEXT, model TEXT, run_tag TEXT, ok INTEGER, latency REAL, err TEXT)")
    return con


def _key(model, temperature, messages, run_tag, attempt):
    blob = json.dumps([model, float(temperature), messages, run_tag, int(attempt)],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cached_call(model, messages, *, run_tag, attempt=0, temperature=0.0,
                num_ctx=4096, max_backoff_tries=6):
    k = _key(model, temperature, messages, run_tag, attempt)
    with _LOCK:
        con = _con()
        row = con.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        con.close()
    if row is not None:
        return row[0], True
    last = None
    for i in range(max_backoff_tries):
        t0 = time.time()
        try:
            out = chat(model, messages, temperature=temperature, num_ctx=num_ctx,
                       timeout=180, retries=1, think=False)
            with _LOCK:
                con = _con()
                con.execute("INSERT INTO calls (ts, model, run_tag, ok, latency, err) "
                            "VALUES (?,?,?,?,?,?)",
                            (_now(), model, run_tag, 1, time.time() - t0, None))
                con.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?)",
                            (k, model, run_tag, attempt, out, _now()))
                con.commit()
                con.close()
            return out, False
        except Exception as exc:
            last = exc
            with _LOCK:
                con = _con()
                con.execute("INSERT INTO calls (ts, model, run_tag, ok, latency, err) "
                            "VALUES (?,?,?,?,?,?)",
                            (_now(), model, run_tag, 0, time.time() - t0, str(exc)[:300]))
                con.commit()
                con.close()
            time.sleep(min(2 ** (i + 1), 60))
    raise RuntimeError(f"{model}: failed after {max_backoff_tries} tries: {last}")


def parse_json_obj(text):
    if text is None:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        t = m.group(1)
    s = t.find("{")
    if s < 0:
        return None
    depth = 0
    for j in range(s, len(t)):
        if t[j] == "{":
            depth += 1
        elif t[j] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(t[s:j + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def choice_call(model, messages, n_options, *, run_tag, temperature=0.0, max_retries=3, allowed=None):
    invalid = 0
    raw = None
    for attempt in range(max_retries + 1):
        msgs = messages
        if attempt > 0:
            msgs = messages + [{"role": "user", "content":
                                f"Your previous reply was not valid. Reply with ONLY a JSON object "
                                f'of the form {{"choice": <{"one of the listing numbers shown" if allowed else f"integer from 1 to {n_options}"}>, '
                                f'"reason": "<one short sentence>"}}.'}]
        raw, _ = cached_call(model, msgs, run_tag=run_tag, attempt=attempt,
                             temperature=temperature)
        obj = parse_json_obj(raw)
        ch = None
        if obj is not None and "choice" in obj:
            v = obj["choice"]
            if isinstance(v, bool):
                v = None
            elif isinstance(v, str) and v.strip().isdigit():
                v = int(v.strip())
            elif isinstance(v, float) and v.is_integer():
                v = int(v)
            if allowed is not None:
                if isinstance(v, int) and v in allowed:
                    ch = allowed.index(v) + 1
            elif isinstance(v, int) and 1 <= v <= n_options:
                ch = v
        if ch is not None:
            return dict(choice=ch, reason=str(obj.get("reason", ""))[:400],
                        attempts=attempt + 1, invalid=invalid, raw=raw)
        invalid += 1
    return dict(choice=None, reason="", attempts=max_retries + 1, invalid=invalid, raw=raw)


def call_stats():
    con = _con()
    rows = con.execute("SELECT model, run_tag, COUNT(*), SUM(ok) FROM calls "
                       "GROUP BY model, run_tag").fetchall()
    tot = con.execute("SELECT COUNT(*), SUM(ok) FROM calls").fetchone()
    con.close()
    return rows, tot


if __name__ == "__main__":
    rows, tot = call_stats()
    for r in rows:
        print(r)
    print("TOTAL attempts, ok:", tot)
