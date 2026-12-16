import os, re, time, threading
from dotenv import load_dotenv
load_dotenv()
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
MODEL = os.getenv("LLM_MODEL", "")
DEFAULT_GEMINI = "gemini-3.5-flash-lite"
# Free tier allows about 15 requests per minute per key, so keep a small gap between calls.
MIN_GAP = float(os.getenv("LLM_MIN_GAP", "4.5"))

_local = threading.local()      # each visitor's session runs in its own thread
_clients = {}                   # one Gemini client per API key
_last_call = {}                 # last call time per API key

def set_api_key(key):
    """Set the Gemini key for the current visitor (public mode). Empty means: use the .env key."""
    _local.key = (key or "").strip()

def _get_key():
    return getattr(_local, "key", "") or os.getenv("GEMINI_API_KEY", "")

def get_api_key():
    return _get_key()

def _get_gemini_client(key):
    if key not in _clients:
        from google import genai
        _clients[key] = genai.Client(api_key=key)
    return _clients[key]

def _pace(key):
    wait = MIN_GAP - (time.time() - _last_call.get(key, 0.0))
    if wait > 0:
        time.sleep(wait)
    _last_call[key] = time.time()

def _retry_delay(msg):
    m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"retryDelay'?\"?\s*:\s*'?\"?(\d+)s", msg)
    return min(float(m.group(1)) + 1, 90) if m else None

def _retry(fn, key, tries=5):
    for attempt in range(tries):
        try:
            _pace(key)
            return fn()
        except Exception as e:
            msg = str(e)
            temporary = any(t in msg for t in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if not temporary or attempt == tries - 1:
                raise
            time.sleep(_retry_delay(msg) or 2 ** (attempt + 1))

def _need_key():
    key = _get_key()
    if not key:
        raise RuntimeError("Gemini API key not found. Please enter your key.")
    return key

def generate(user_prompt, system_prompt, max_tokens=1000):
    if PROVIDER == "gemini":
        key = _need_key()
        from google.genai import types
        client = _get_gemini_client(key)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max(max_tokens, 4096))
        response = _retry(lambda: client.models.generate_content(
            model=MODEL or DEFAULT_GEMINI, contents=user_prompt, config=config), key)
        return response.text or ""
    if PROVIDER == "ollama":
        import requests
        response = requests.post("http://localhost:11434/api/chat", json={
            "model": MODEL or "llama3.2", "stream": False,
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_prompt}]}, timeout=180)
        response.raise_for_status()
        return response.json()["message"]["content"]
    raise ValueError("LLM_PROVIDER must be gemini or ollama.")

def generate_vision(image_bytes, mime_type, prompt):
    """Read text from an image using Gemini (used for OCR)."""
    key = _need_key()
    from google.genai import types
    client = _get_gemini_client(key)
    part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    response = _retry(lambda: client.models.generate_content(
        model=MODEL or DEFAULT_GEMINI, contents=[part, prompt]), key)
    return response.text or ""