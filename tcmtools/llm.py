"""Client for a model served by vLLM (OpenAI-compatible interface).

raw : the chat template is applied here and tool calls are parsed here (Qwen3.5, MiniCPM5, Granite 4.2).
chat: template, reasoning and tool calls are handled by the vLLM parsers (Gemma 4, ERNIE-4.5, GLM-4.7).
Decoding parameters come from the generation_config.json of the model, or from the argument `sampling`.
"""
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_TOKENS = 32768
END_MARKS = ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>", "</s>", "<|end|>")
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FUNC = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)
MC_FUNC = re.compile(r'<function\s+name="([^"]+)"\s*>(.*?)</function>', re.S)           # MiniCPM5
MC_PARAM = re.compile(r'<param\s+name="([^"]+)"\s*>(.*?)</param>', re.S)
CALL_START = re.compile(r'<tool_call>|<function\s+name="')
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _value(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def _parse_block(block):
    m = FUNC.search(block)
    if m:
        return m.group(1), {k: _value(v) for k, v in PARAM.findall(m.group(2))}
    try:
        obj = json.loads(block)
        return obj["name"], obj.get("arguments") or {}
    except (json.JSONDecodeError, KeyError, TypeError):
        return "", {}


def parse_calls(text):
    """[(source text, (tool name, arguments)), ...]"""
    ok = [(b, c) for b in CALL.findall(text) if (c := _parse_block(b))[0]]
    if ok:
        return ok
    clean = lambda v: re.sub(r"^<!\[CDATA\[(.*)\]\]>$", r"\1", v.strip(), flags=re.S).strip()
    return [(m.group(0), (m.group(1), {k: _value(clean(v)) for k, v in MC_PARAM.findall(m.group(2))})) for m in MC_FUNC.finditer(text)]


def salvage_call(body):
    """A list argument cut off by the output limit: the items already complete (at most 8) are used."""
    m = re.search(r"<tool_call>\s*<function=([^>\s]+)>\s*<parameter=([^>\s]+)>\s*\[(.*)$", body, re.S)
    if not m or "</tool_call>" in body[m.start():]:
        return []
    items = list(dict.fromkeys(re.findall(r'"([^"\n]{1,40})"\s*,', m.group(3))))[:8]
    if not items:
        return []
    name, p = m.group(1), m.group(2)
    return [(f"<function={name}>\n<parameter={p}>\n{json.dumps(items, ensure_ascii=False)}\n</parameter>\n</function>", (name, {p: items}))]


def read_output(text, tools, salvage):
    """Raw output -> {content, tool_calls, blocks}. The reasoning is not kept in the conversation."""
    if tools and "</think>" not in text:                 # tool call written without closing the reasoning: the reasoning ends there, as in the vLLM parser
        m = CALL_START.search(text)
        if m and parse_calls(text[m.start():]):
            text = text[:m.start()] + "</think>\n\n" + text[m.start():]
    if "</think>" not in text:                           # output limit reached while reasoning: no answer in this turn
        text += "\n</think>\n\n"
    body = text.split("</think>")[-1].strip()
    calls = parse_calls(body) or (salvage_call(body) if salvage else [])
    return {"content": body, "tool_calls": [c for _, c in calls], "blocks": [b for b, _ in calls]}


class Model:
    def __init__(self, path, base_url, mode="raw", seed=0, workers=96, sampling=None, timeout=14400):
        self.name, self.base, self.mode = path.rstrip("/").split("/")[-1], base_url.rstrip("/"), mode
        self.seed, self.workers, self.timeout = seed, workers, timeout
        if sampling is None:
            g = Path(path) / "generation_config.json"
            cfg = json.loads(g.read_text(encoding="utf-8")) if g.exists() else {}
            sampling = {k: cfg[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty") if k in cfg} if cfg.get("do_sample") else {"temperature": 0}
        self.sampling = sampling
        if mode == "raw":
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.lock, self.usage = threading.Lock(), {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    def chat(self, conversations, tools=None, salvage=False):
        """One turn for each conversation, with thinking enabled."""
        if not conversations:
            return []
        one = self._chat if self.mode == "chat" else self._raw
        with ThreadPoolExecutor(min(self.workers, len(conversations))) as ex:
            return list(ex.map(lambda c: one(c, tools, salvage), conversations))

    def add_tools(self, conversation, reply, calls, results):
        """Appends the calls and their results to the conversation."""
        if self.mode == "chat":
            ids = [f"call_{len(conversation)}_{k}" for k in range(len(calls))]
            conversation.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for i, (n, a) in zip(ids, calls)]})
            conversation.extend({"role": "tool", "tool_call_id": i, "content": r} for i, r in zip(ids, results))
            return
        blocks = reply["blocks"][: len(calls)]
        conversation.append({"role": "assistant", "content": "\n".join(b if b.startswith("<function name=") else f"<tool_call>\n{b}\n</tool_call>" for b in blocks)})
        conversation.extend({"role": "tool", "content": r} for r in results)

    def _raw(self, messages, tools, salvage):
        prompt = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        d = self._post("/completions", {"model": self.name, "prompt": prompt, "max_tokens": MAX_TOKENS, "seed": self.seed,
                                        "skip_special_tokens": False, "add_special_tokens": False, **self.sampling})
        text = d["choices"][0]["text"]
        for mark in END_MARKS:
            text = text.split(mark)[0]
        return read_output(text.strip(), tools, salvage)

    def _chat(self, messages, tools, salvage):
        request = {"model": self.name, "messages": messages, "max_tokens": MAX_TOKENS, "seed": self.seed,
                   "chat_template_kwargs": {"enable_thinking": True}, **self.sampling, **({"tools": tools} if tools else {})}
        m = self._post("/chat/completions", request)["choices"][0]["message"]
        calls = []
        for c in m.get("tool_calls") or []:
            try:
                calls.append((c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")))
            except json.JSONDecodeError:
                calls.append((c["function"]["name"], {}))
        return {"content": (m.get("content") or "").strip(), "tool_calls": calls, "blocks": []}

    def _post(self, route, request):
        last = ""
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.base + route, data=json.dumps(request, ensure_ascii=False).encode("utf-8"),
                                             headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"})
                with _opener.open(req, timeout=self.timeout) as r:
                    d = json.loads(r.read().decode("utf-8"))
                u = d.get("usage") or {}
                with self.lock:
                    self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                    self.usage["completion_tokens"] += u.get("completion_tokens", 0)
                    self.usage["calls"] += 1
                return d
            except urllib.error.HTTPError as e:
                if e.code == 400:                        # input longer than the context: counted as no answer
                    return {"choices": [{"text": "", "message": {"content": ""}}]}
                last = f"HTTP {e.code}"
            except Exception as e:
                last = repr(e)[:200]
            time.sleep(2 + 3 * attempt)
        raise RuntimeError(f"{self.name}: request failed: {last}")
