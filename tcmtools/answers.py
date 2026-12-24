"""Reads the chosen syndrome or elements from an answer."""
import json
import re

_JSON = re.compile(r"\{[^{}]*\}", re.S)


def parse_pattern(answer, names):
    """The longest candidate name that occurs in the answer, or None."""
    return next((v for v in sorted(names, key=len, reverse=True) if v in (answer or "")), None)


def parse_elements(answer, names):
    """0/1 for each candidate element, from the list "out" of the JSON answer."""
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    for cand in [text.strip(), *reversed(_JSON.findall(text))]:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("out"), list):
            return [int(n in obj["out"]) for n in names]
    return [0] * len(names)
