import hashlib, json, os, random, re, threading, time
from collections import deque
from openai import (OpenAI, RateLimitError, APIError, AuthenticationError, PermissionDeniedError, NotFoundError,
                    BadRequestError)
from config import ROOT, RUNS, REASONING, MIN_COMPLETION

def load_env():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

class Cache:
    def __init__(self, path):
        self.path, self.lock, self.mem = path, threading.Lock(), {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.open():
                d = json.loads(line)
                self.mem[d["key"]] = d["val"]

    def get(self, key):
        return self.mem.get(key)

    def put(self, key, val):
        with self.lock:
            self.mem[key] = val
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "val": val}) + "\n")

class TokenLimiter:
    def __init__(self, tpm):
        self.tpm, self.lock, self.log = tpm, threading.Lock(), deque()

    def wait(self, est):
        if not self.tpm:
            return
        while True:
            with self.lock:
                now = time.time()
                while self.log and now - self.log[0][0] > 60:
                    self.log.popleft()
                used = sum(t for _, t in self.log)
                if used + est <= self.tpm:
                    self.log.append((now, est))
                    return
            time.sleep(1.0)

LIMITERS = {}

# Gemma 4 on the Gemini API writes its reasoning into the reply inside <thought> tags. Only the text after it is the
# answer, so it is removed before parsing (also an unclosed tag, when the reply was cut off while thinking).
THOUGHT = re.compile(r"<(thought|think)>.*?(?:</\1>|$)", re.S)

def visible(model, text):
    return THOUGHT.sub("", text or "").strip() if model.startswith(("gemma", "gemini")) else text

# LLM_PROVIDER=gemini sends the same OpenAI-style calls to Google's Gemini API (free tier) instead of Groq.
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
}

def provider(model=""):
    load_env()
    if model.startswith(("gemma", "gemini")):  # Gemma and Gemini models are only served on the Gemini API
        return "gemini"
    return os.environ.get("LLM_PROVIDER", "groq").lower()

# A wrong or missing key, no access, or an unknown model fails the same way every time: raise at once instead of
# retrying (before Dec 3 a 401 was retried 40 times, about 20 minutes). Other errors, 400 included, retry as before.
NO_RETRY = (AuthenticationError, PermissionDeniedError, NotFoundError)

class CacheMiss(RuntimeError):
    """A cache-only client was asked for a call that is not in the cache."""

def has_key(model):
    """True if the API key for this model's provider is set (in the environment or .env)."""
    return bool(os.environ.get(PROVIDERS[provider(model)][1], "").strip())

def wait_seconds(msg):
    """Parse Groq's 'try again in 1h2m3.4s' (or '850ms') or Gemini's 'retry in 23.4s' into seconds. None if absent."""
    g = re.search(r"retry(?:Delay)?['\"]?:?\s*(?:in\s*)?['\"]?([\d.]+)s", msg)
    if g:
        return float(g.group(1))
    m = re.search(r"try again in ((?:[\d.]+h)?(?:[\d.]+m(?!s))?(?:[\d.]+s)?(?:[\d.]+ms)?)", msg)
    if not m or not m.group(1):
        return None
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1)):
        total += float(num) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total

class LLM:
    def __init__(self, model, base_url=None, key_env=None, cache_path=RUNS / "cache.jsonl", cache_only=False):
        self.cache_only = cache_only  # True: replay cached calls only; a miss raises CacheMiss (no API call)
        self.provider = provider(model)
        default_url, default_key = PROVIDERS[self.provider]
        self.model = model
        self.client = OpenAI(base_url=base_url or os.environ.get("LLM_BASE_URL", default_url),
                             api_key=os.environ.get(key_env or default_key, "missing"))
        self.cache = Cache(cache_path)
        tpm = int(os.environ.get("LLM_TPM", "0"))
        self.limiter = LIMITERS.setdefault(model, TokenLimiter(tpm))
        rpm = int(os.environ.get("LLM_RPM", "0"))  # Gemini free tier caps requests per minute
        self.req_limiter = LIMITERS.setdefault(("rpm", model), TokenLimiter(rpm))

    def chat(self, messages, temperature=0.0, max_tokens=400, sample=0):
        effort = REASONING.get(self.model)
        gemini = self.provider == "gemini"
        if effort is None and gemini and self.model.startswith("gemini"):
            effort = os.environ.get("LLM_REASONING", "low")  # Gemini 3 models think; keep it short
        # thinking tokens come out of the same output budget, so a Gemini or Gemma reply needs room for them
        max_tokens = max(max_tokens, MIN_COMPLETION.get(self.model, int(os.environ.get("LLM_MIN_COMPLETION", 2048)) if gemini else 0))
        key = hashlib.sha256(json.dumps([self.model, messages, temperature, max_tokens, sample, effort]).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            return {**hit, "text": visible(self.model, hit["text"]), "cached": True}
        if self.cache_only:
            raise CacheMiss(f"{self.model}: this call is not in the cache")
        extra = {"reasoning_effort": effort} if effort else {}
        seed = {"seed": sample} if self.provider != "gemini" else {}  # the Gemini API rejects the seed field
        send = messages
        if self.model.startswith("gemma"):
            # Gemma on the Gemini API has no system role: put the system text at the top of the first user turn.
            sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            rest = [dict(m) for m in messages if m["role"] != "system"]
            if sys_txt and rest:
                rest[0]["content"] = sys_txt + "\n\n" + rest[0]["content"]
            send = rest
        est = int(len(json.dumps(messages)) / 3.2) + 20
        fails = daily_waits = 0
        while fails < 40:
            try:
                self.limiter.wait(est)
                self.req_limiter.wait(1)
                t0 = time.time()
                r = self.client.chat.completions.create(model=self.model, messages=send,
                                                        temperature=temperature, max_tokens=max_tokens,
                                                        extra_body=extra, **seed)
                u = r.usage
                val = {"text": r.choices[0].message.content or "",
                       "in_tok": u.prompt_tokens, "out_tok": u.completion_tokens,
                       # hidden thinking: the Gemini API counts it only in total_tokens (0 on Groq)
                       "think_tok": max(0, (u.total_tokens or 0) - u.prompt_tokens - u.completion_tokens),
                       "latency": round(time.time() - t0, 3)}
                self.cache.put(key, val)
                return {**val, "text": visible(self.model, val["text"]), "cached": False}
            except NO_RETRY:
                raise
            except (RateLimitError, APIError) as e:
                msg = str(e)
                if isinstance(e, BadRequestError) and ("api key" in msg.lower() or "api_key" in msg.lower()):
                    raise  # the Gemini API answers a wrong key with 400 ("API key not valid"); other 400s retry as before
                if os.environ.get("LLM_LOG_LIMITS") == "1":  # print the provider's limit message (it names the quota)
                    print(f"  [{self.model}] {type(e).__name__}: {msg[:600]}", flush=True)
                daily = "per day" in msg or "(TPD)" in msg or "(RPD)" in msg or "PerDay" in msg
                if daily and os.environ.get("LLM_WAIT_DAILY") == "1" and daily_waits < 300:
                    # free tier: the daily bucket refills slowly, so wait and retry instead of stopping.
                    # A daily-cap wait is not a failed attempt (before Nov 29 it was, and calls that waited
                    # more than 40 rounds were dropped). 300 waits is more than a day.
                    daily_waits += 1
                    wait = min(max(wait_seconds(msg) or 300, 30), 1800)
                    print(f"  daily cap, waiting {wait:.0f}s", flush=True)
                    time.sleep(wait + random.uniform(1, 10))
                    continue
                fails += 1
                if daily or fails == 40:
                    raise
                wait = wait_seconds(msg)
                wait = wait if wait is not None else min(60, 2 ** min(fails, 5))
                time.sleep(wait + random.uniform(0.5, 2.0))
        raise RuntimeError(f"{self.model}: no answer after 40 attempts")  # the item is skipped and retried on the next run
