"""The eval spec, the prompt every model gets, and the final answer cut from a raw completion.

Both backends generate from the string `render_prompt` returns and hand the raw continuation to `extract_answer`,
so prompt and answer handling cannot differ between them.
"""

import json
import re
from functools import cache
from pathlib import Path

import yaml

SPEC_PATH = Path(__file__).with_name("eval_spec.yaml")


@cache
def load_spec() -> dict:
    return yaml.safe_load(SPEC_PATH.read_text())


def require_family(model_type: str) -> dict:
    """Return the spec's per-family settings for a config.model_type; raises KeyError for a family it lacks."""
    families = load_spec()["prompting"]["per_family"]
    if model_type not in families:
        raise KeyError(
            f"model_type {model_type!r} has no entry under prompting.per_family in {SPEC_PATH.name}; "
            f"add its template kwargs, answer markers and stop tokens there (known: {sorted(families)})"
        )
    return families[model_type]


def build_messages(item: dict) -> list[dict]:
    """System and user turns for one item, written as MySoma's server writes them (JSON.stringify per field)."""
    prompting = load_spec()["prompting"]
    fields = {
        "story_title_json": json.dumps(item["story_title"], ensure_ascii=False),
        "story_pages_json": json.dumps(item.get("story_pages") or [], ensure_ascii=False),
        "selected_word_json": json.dumps(item["selected_word"], ensure_ascii=False),
        "mode_json": json.dumps(item["mode"]),
        "question_json": json.dumps(item["question"], ensure_ascii=False),
    }
    lines = prompting["user_template"].split("\n")
    if not item.get("story_pages"):
        lines = [line for line in lines if not line.startswith("Story text:")]
    user = "\n".join(lines).format(**fields)
    return [{"role": "system", "content": prompting["system_prompt"]}, {"role": "user", "content": user}]


def render_messages(tokenizer, messages: list[dict], family: dict) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **family["template_kwargs"]
    )


def render_prompt(tokenizer, item: dict, family: dict) -> str:
    return render_messages(tokenizer, build_messages(item), family)


def extract_answer(raw: str, family: dict) -> str:
    """The scored reply: text after the family's answer marker, cut at its first end marker, thought blocks removed.

    A family with an answer marker whose completion never reaches it (gpt-oss without a final channel) yields "".
    """
    text = raw
    if family["answer_after"]:
        if family["answer_after"] not in text:
            return ""
        text = text.rsplit(family["answer_after"], 1)[1]
    for pattern in family["strip_blocks"]:
        text = re.sub(pattern, "", text, flags=re.S)
    ends = [i for marker in family["answer_end"] if (i := text.find(marker)) != -1]
    if ends:
        text = text[: min(ends)]
    return text.strip()
