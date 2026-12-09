"""Generator trial: ten Kiswahili tutor prompts from train-split stories, each answered by every candidate model through
OpenRouter, then one offline blind sheet where the participant picks the most natural Kiswahili per prompt. Model names
never reach the sheet: the replies are labelled A, B, C in a per-prompt shuffled order, and the key is written apart.

python -m soma_buddy.generator_trial <kept_stories.jsonl> <out_dir>
"""

import html
import json
import random
import sys
import threading
import urllib.request
from pathlib import Path

from soma_buddy.prompts import build_messages
from soma_buddy.train_items import SPLIT_PATH, is_syllable_word, story_words

CANDIDATES = ("mistralai/mistral-large-4-0", "deepseek/deepseek-v3.2", "cohere/command-a")
# A model is named <service>:<model id>, as generated_with records it; a bare id is an OpenRouter model.
ENDPOINTS = {"openrouter": "https://openrouter.ai/api/v1/chat/completions",
             "nebius": "https://api.tokenfactory.nebius.com/v1/chat/completions"}  # fmt: skip
# One child turn per app mode; the selected word fills the {word} slot.
ASKS = (
    ("sound", "Neno {word} linagawanywaje kwa silabi?"),
    ("sound", "Nisaidie kutamka {word}."),
    ("explain", "{word} maana yake ni nini?"),
    ("explain", "Sielewi neno {word}."),
    ("explain", "Neno {word} linamaanisha nini kwenye hadithi hii?"),
    ("sentence", "Nitumie {word} kwenye sentensi."),
    ("sentence", "Nipe mfano wa sentensi yenye neno {word}."),
    ("encourage", "Hadithi hii ni ngumu, siwezi."),
    ("explain", "Kwa nini mhusika alifanya hivyo?"),
    ("encourage", "Nimemaliza kusoma ukurasa huu!"),
)
SAMPLING = {"temperature": 0.7, "max_tokens": 200}
# Mistral Large 4 always reasons (effort none is refused); the lowest effort and room past its reasoning for the reply.
# DeepSeek and Kimi write without their thinking pass: under the 1,500-token cap, thinking spent the whole output on
# some calls and returned no reply.
MODEL_SAMPLING = {"mistralai/mistral-large-4-0": {"reasoning": {"effort": "low"}, "max_tokens": 2000},
                  "deepseek-ai/DeepSeek-V4-Pro-0813": {"chat_template_kwargs": {"thinking": False}},
                  "moonshotai/Kimi-K3.1-Pro": {"chat_template_kwargs": {"thinking": False}}}  # fmt: skip

usage_log: list[Path] = []  # where each call's token counts are appended, once log_usage_to names a file
_usage_lock = threading.Lock()


def log_usage_to(path: Path) -> None:
    """Append each later call's token counts to ``path`` as one JSON line, so a killed or resumed job keeps its spend."""
    usage_log[:] = [path]


def read_usage(path: Path) -> dict[str, dict[str, int]]:
    """The token counts in a usage log, summed per model: prompt and completion (reasoning included)."""
    totals: dict[str, dict[str, int]] = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        call = json.loads(line)
        counts = totals.setdefault(call["model"], {"calls": 0, "prompt": 0, "completion": 0})
        counts["calls"] += 1
        counts["prompt"] += call["prompt"]
        counts["completion"] += call["completion"]
    return totals


def trial_items(stories: dict[str, dict], train_units: list[str], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    units = rng.sample([u for u in train_units if u in stories], len(ASKS))
    items = []
    for (mode, ask), unit in zip(ASKS, units, strict=True):
        story = stories[unit]
        word = rng.choice(sorted(w for w in story_words(story) if is_syllable_word(w)))
        items.append({"id": f"gen-trial-{len(items):02d}", "unit": unit, "story_title": story["title"],
                      "story_pages": story["pages"], "selected_word": word, "mode": mode,
                      "question": ask.format(word=word), "language": "sw"})  # fmt: skip
    return items


def complete(model: str, messages: list[dict], attempts: int = 3, **overrides) -> str:
    """The reply text; a reply that comes back empty (a reasoning model out of tokens) is asked for again.
    ``model`` is <service>:<id> or a bare OpenRouter id; ``overrides`` replace sampling fields, such as max_tokens."""
    service, model_id = model.split(":", 1) if ":" in model else ("openrouter", model)
    body = json.dumps(
        {"model": model_id, "messages": messages, **SAMPLING, **MODEL_SAMPLING.get(model_id, {}), **overrides}
    ).encode()
    request = urllib.request.Request(
        ENDPOINTS[service], data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer proxy-injected"},
    )  # fmt: skip
    for _ in range(attempts):
        with urllib.request.urlopen(request, timeout=300) as response:
            reply = json.loads(response.read())
        choice, used = reply["choices"][0], reply.get("usage") or {}
        if usage_log:
            line = json.dumps({"model": model, "prompt": used.get("prompt_tokens") or 0,
                               "completion": used.get("completion_tokens") or 0})  # fmt: skip
            with _usage_lock, usage_log[0].open("a") as log:
                log.write(line + "\n")
        if (choice["message"].get("content") or "").strip():
            return choice["message"]["content"].strip()
    raise RuntimeError(
        f"{model} returned no reply text in {attempts} attempts (last finish: {choice.get('finish_reason')})"
    )


def build_sheet(items: list[dict], replies: dict[str, dict[str, str]], seed: int = 1) -> tuple[str, dict]:
    """The blind sheet's HTML and its key (prompt id -> label -> model). Markdown bold, which only some models write,
    is dropped from the shown text so formatting does not identify a model; the stored replies keep it."""
    rng, key, blocks = random.Random(seed), {}, []
    for item in items:
        models = list(CANDIDATES)
        rng.shuffle(models)
        key[item["id"]] = dict(zip("ABC", models, strict=True))
        options = "".join(
            f'<div class="r"><b>{label}</b> {html.escape(replies[item["id"]][m].replace("**", ""))}'
            f'<label><input type="radio" name="{item["id"]}" value="{label}"> most natural</label></div>'
            for label, m in key[item["id"]].items()
        )
        blocks.append(
            f"<section><h3>{item['id']} · {html.escape(item['story_title'])} · mode {item['mode']}</h3>"
            f"<p><b>Neno:</b> {html.escape(item['selected_word'])} · <b>Mtoto:</b> {html.escape(item['question'])}</p>"
            f'{options}<textarea name="{item["id"]}-note" placeholder="maoni (hiari)"></textarea></section>'
        )
    page = f"""<!doctype html><meta charset="utf-8"><title>Soma Buddy generator trial (blind)</title>
<style>body{{font:16px system-ui;max-width:820px;margin:auto;padding:1em}}.r{{border:1px solid #ccc;padding:.6em;
margin:.4em 0;border-radius:6px}}label{{display:block;margin-top:.3em}}textarea{{width:100%}}</style>
<h1>Which reply reads as the most natural Kiswahili for a Kenyan child?</h1>
<p>Ten prompts, three replies each, labelled A to C in a shuffled order. Pick one per prompt; notes are optional.</p>
{"".join(blocks)}<button onclick="exportCsv()">Export CSV</button>
<script>function exportCsv(){{const rows=[["prompt_id","pick","note"]];
document.querySelectorAll("section").forEach(s=>{{const id=s.querySelector("textarea").name.replace("-note","");
const p=s.querySelector("input:checked");rows.push([id,p?p.value:"",s.querySelector("textarea").value]);}});
const csv=rows.map(r=>r.map(c=>'"'+String(c).replace(/"/g,'""')+'"').join(",")).join("\\n");
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\\ufeff"+csv],{{type:"text/csv"}}));
a.download="generator_trial_picks.csv";a.click();}}</script>"""
    return page, key


def main() -> None:
    kept, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text())["languages"]["sw"]
    rows = (json.loads(line) for line in kept.read_text(encoding="utf-8").splitlines() if line.strip())
    stories = {f"asb:{r['id']}": r for r in rows if r["language"] == "sw"}
    items = trial_items(stories, split["train"])
    replies = {i["id"]: {m: complete(m, build_messages(i)) for m in CANDIDATES} for i in items}
    page, key = build_sheet(items, replies)
    (out / "generator_trial_items.jsonl").write_text(
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8"
    )
    (out / "generator_trial_replies.json").write_text(json.dumps(replies, ensure_ascii=False, indent=1), "utf-8")
    (out / "generator_trial_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    (out / "generator_trial_blind.html").write_text(page, encoding="utf-8")
    sys.stdout.write(f"{len(items)} prompts x {len(CANDIDATES)} models -> {out}\n")


if __name__ == "__main__":
    main()
