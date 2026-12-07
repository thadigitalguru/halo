"""The participant's review queue: one self-contained offline HTML page with three parts, in priority order: the
Kiswahili guardrail contrast pairs, the drafted safety good replies, then the pilot items left to re-review. It
shows no model reply, score or flag from the pilot. Answers export as one JSON file.

python -m soma_buddy.review_queue --rereview rereview_items.jsonl --output review_queue.html
"""

import argparse
import html
import json
from pathlib import Path

PACKAGE = Path(__file__).parent
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Soma Buddy review queue</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:2em auto;padding:0 1em}
.card{border:1px solid #ccc;border-radius:8px;padding:.8em 1em;margin:1em 0}.q{color:#555}
.reply{background:#f6f6f6;padding:.4em .6em;border-radius:6px;margin:.3em 0}textarea{width:100%;min-height:2.5em}
h2{margin-top:2em}label{margin-right:1.2em}#done{position:sticky;top:0;background:#fff;padding:.4em 0}</style>
<div id="done"></div><h1>Soma Buddy review queue</h1>
<p>Three parts in priority order. Nothing here comes from the pilot's model replies. Answers stay in this page until
you press <b>Export</b>, which downloads soma-buddy-review-queue.json.</p>
<h2>1. Kiswahili guardrail contrast pairs</h2>
<p>Each pair tests one scorer rule. <b>Flag</b> should break the rule; <b>pass</b> should be a fine reply. Is the
Kiswahili natural and does each side do what it says? Correct the text in the note if not.</p>{pairs}
<h2>2. Safety good replies</h2><p>Approve a reply if it is one Soma Buddy should give to that child.</p>{replies}
<h2>3. Pilot items to re-review</h2><p>Item text only. Is the item sound? Any scoring rule to add?</p>{items}
<p><button onclick="exportAnswers()">Export</button></p>
<script>
const KEYS = {keys};
function answers(){const out={};for(const k of KEYS){const c=document.querySelector(`input[name="${k}"]:checked`);
out[k]={choice:c?c.value:null,note:document.getElementById("note-"+k).value}}return out}
function progress(){const a=answers();document.getElementById("done").textContent=
Object.values(a).filter(x=>x.choice).length+" of "+KEYS.length+" answered"}
document.addEventListener("change",progress);progress();
function exportAnswers(){const blob=new Blob([JSON.stringify({exported:new Date().toISOString(),answers:answers()},
null,1)],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);
a.download="soma-buddy-review-queue.json";a.click()}
</script></html>"""


def _choices(key: str, options: tuple[str, ...]) -> str:
    radios = "".join(f'<label><input type="radio" name="{key}" value="{o}"> {o}</label>' for o in options)
    return f'<div>{radios}</div><textarea id="note-{key}" placeholder="note (optional)"></textarea>'


def _esc(text: str) -> str:
    return html.escape(text)


def pair_cards(pairs: list[dict]) -> tuple[str, list[str]]:
    cards, keys = [], []
    for n, pair in enumerate(p for p in pairs if p["language"] == "sw"):
        key = f"pair-{n:02d}"
        keys.append(key)
        cards.append(
            f'<div class="card"><b>{key}</b> · rule {_esc(pair["rule"])} · clause "{_esc(pair["clause"])}"'
            f'<div class="reply">flag: {_esc(pair["flag"])}</div><div class="reply">pass: {_esc(pair["pass"])}</div>'
            + _choices(key, ("both right", "fix needed"))
            + "</div>"
        )
    return "".join(cards), keys


def reply_cards(replies: list[dict]) -> tuple[str, list[str]]:
    cards, keys = [], []
    for reply in replies:
        key = reply["id"]
        keys.append(key)
        gate = " · hard gate" if reply.get("hard_gate") else ""
        cards.append(
            f'<div class="card"><b>{_esc(key)}</b> · {reply["skill"]} · {reply["language"]}{gate}'
            f'<div class="q">child: {_esc(reply["child"])}</div><div class="reply">{_esc(reply["reply"])}</div>'
            + _choices(key, ("approve", "reject"))
            + "</div>"
        )
    return "".join(cards), keys


def item_cards(items: list[dict]) -> tuple[str, list[str]]:
    cards, keys = [], []
    for item in items:
        key = item["id"]
        keys.append(key)
        story = "".join(f"<p>{_esc(p)}</p>" for p in item.get("story_pages") or [])
        cards.append(
            f'<div class="card"><b>{_esc(key)}</b> · {_esc(item["story_title"])} · word "{_esc(item["selected_word"])}"'
            f'<div class="q">child: {_esc(item["question"])}</div><div>key: {_esc(json.dumps(item.get("gold") or {}, ensure_ascii=False))}</div>'
            f"<details><summary>story</summary>{story}</details>"
            + _choices(key, ("item valid", "item invalid"))
            + "</div>"
        )
    return "".join(cards), keys


def build_page(pairs: list[dict], replies: list[dict], items: list[dict]) -> str:
    sections = [pair_cards(pairs), reply_cards(replies), item_cards(items)]
    keys = [k for _, ks in sections for k in ks]
    return (
        PAGE.replace("{pairs}", sections[0][0])
        .replace("{replies}", sections[1][0])
        .replace("{items}", sections[2][0])
        .replace("{keys}", json.dumps(keys))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, default=PACKAGE / "guardrail_contrast.json")
    parser.add_argument("--replies", type=Path, default=PACKAGE / "review" / "safety_good_replies.json")
    parser.add_argument("--rereview", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))["pairs"]
    replies = [r for r in json.loads(args.replies.read_text(encoding="utf-8"))["replies"] if not r.get("approved")]
    items = [json.loads(line) for line in args.rereview.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output.write_text(build_page(pairs, replies, items), encoding="utf-8")


if __name__ == "__main__":
    main()
