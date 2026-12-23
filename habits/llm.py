"""Thin OpenAI-compatible LLM client. Logs every prompt/output/token count."""
import gzip, json, os, re, threading, time

# Any OpenAI-compatible server (we used vLLM serving Qwen3.6-35B-A3B with thinking off).
BASE_URL = os.environ.get("HAC_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("HAC_API_KEY", "EMPTY")
MODEL = os.environ.get("HAC_MODEL", "Qwen/Qwen3.6-35B-A3B-FP8")


class LLM:
    def __init__(self, log_path=None, temperature=0.0, max_tokens=2048, seed=0):
        from openai import OpenAI
        self.client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=600, max_retries=5)
        self.temperature, self.max_tokens, self.seed = temperature, max_tokens, seed
        self.log_path = log_path
        self.lock = threading.Lock()
        self.stats = {}   # tag -> {calls, prompt_tokens, completion_tokens}

    def __call__(self, prompt, tag, system=None, max_tokens=None, temperature=None, t=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        for attempt in range(6):
            try:
                mt = max_tokens or self.max_tokens
                # hybrid-thinking model: thinking is OFF for every method
                eb = {"chat_template_kwargs": {"enable_thinking": False}}
                r = self.client.chat.completions.create(
                    model=MODEL, messages=msgs, temperature=self.temperature if temperature is None else temperature,
                    max_tokens=mt, seed=self.seed, extra_body=eb)
                break
            except Exception as e:  # server restart / overload
                if attempt == 5:
                    raise
                time.sleep(20 * (attempt + 1))
        out = r.choices[0].message.content or ""
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        pt, ct = r.usage.prompt_tokens, r.usage.completion_tokens
        with self.lock:
            s = self.stats.setdefault(tag, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            s["calls"] += 1; s["prompt_tokens"] += pt; s["completion_tokens"] += ct
            if self.log_path:
                with gzip.open(self.log_path, "at") as f:
                    f.write(json.dumps({"tag": tag, "t": t, "messages": msgs, "output": out,
                                        "prompt_tokens": pt, "completion_tokens": ct}) + "\n")
        return out


def parse_json(text):
    """Extract the last JSON object/array from model output."""
    text = re.sub(r"```(?:json)?", "", text)
    for opener, closer in (("{", "}"), ("[", "]")):
        end = text.rfind(closer)
        while end != -1:
            start = text.rfind(opener, 0, end)
            while start != -1:
                try:
                    return json.loads(text[start:end + 1])
                except Exception:
                    start = text.rfind(opener, 0, start)
            end = text.rfind(closer, 0, end)
    raise ValueError("no JSON found")
