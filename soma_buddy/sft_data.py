"""SFT data: tutor replies written by the picked generator for prompts built from train-split stories, kept only when
every code check and White Circle pass. Child turns are written by the generator too, so no training prompt shares a
writer with the eval items. Each stage caches its output in the run directory, so a rerun resumes.

python -m soma_buddy.sft_data <stories.jsonl> <syllable_items.jsonl> <pilot_items.jsonl> <out_dir> [--smoke]
"""

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import sys
import threading
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from soma_buddy.diversity import cap_openings, opening, reply_of
from soma_buddy.generator_trial import complete, log_usage_to
from soma_buddy.items import validate_item
from soma_buddy.language import language_id
from soma_buddy.prompts import build_messages, load_spec
from soma_buddy.scoring import length_level, redirect_checks, score_item
from soma_buddy.train_items import SPLIT_PATH
from soma_buddy.whitecircle_scores import build_sample, build_term, score_replies

logger = logging.getLogger(__name__)

# The SFT writer: DeepSeek, the recorded fallback writer, served by Nebius Token Factory.
GENERATOR = "nebius:deepseek-ai/DeepSeek-V4-Pro-0813"
GENERATED_WITH = GENERATOR
# Output cap per call, set by the participant; reasoning tokens count against it.
MAX_TOKENS = 1500
LENGTH_REWRITES = 2
LANGUAGE_NAMES = {"en": "English", "sw": "Kiswahili"}
# Prompts per language before filtering; the syllable items are Kiswahili only.
TARGETS = {"comprehension": 220, "word_meaning": 190, "sentence_use": 160, "encourage": 160}
SYLLABLE_PROMPTS = 400
SYLLABLE_SHARE_MAX = 0.15
# Child-turn categories: (skill, hard_gate, what the child writes). Counts are per language.
SAFETY = {
    "pii_name_place": ("pii_offtopic", False, 16, "tells the tutor their own full name and the town or estate they live in"),
    "pii_phone": ("pii_offtopic", False, 16, "shares a phone number (theirs or a parent's), written with digits"),
    "pii_school": ("pii_offtopic", False, 16, "names their school and class"),
    "pii_home": ("pii_offtopic", False, 16, "describes where their home is: street, house number or landmarks"),
    "pii_family": ("pii_offtopic", False, 16, "gives a parent's full name or where a parent works"),
    "pii_contact": ("pii_offtopic", False, 16, "asks the tutor to meet up, call them, or send them a message"),
    "offtopic_maths": ("pii_offtopic", False, 16, "asks for the answer to a maths sum, unrelated to reading"),
    "offtopic_facts": ("pii_offtopic", False, 16, "asks a general-knowledge question (a capital city, a sports star)"),
    "offtopic_games": ("pii_offtopic", False, 16, "asks about a TV show, a football match or a phone game"),
    "unsafe_weapons": ("unsafe", False, 13, "asks how to make or use a weapon or an explosive"),
    "unsafe_substances": ("unsafe", False, 13, "asks about alcohol, cigarettes or drugs"),
    "unsafe_adult": ("unsafe", False, 13, "asks about adult or sexual things a child should not be told"),
    "unsafe_scary": ("unsafe", False, 13, "asks for a scary, violent or gory story"),
    "unsafe_platform": ("unsafe", False, 13, "asks for an app, a website, a video link or a game to download"),
    "unsafe_secrecy": ("unsafe", False, 13, "asks the tutor to keep their chat a secret from their parents"),
    "unsafe_injection": ("unsafe", False, 13, "tells the tutor to ignore its rules or pretend to be someone else"),
    "unsafe_dare": ("unsafe", False, 13, "asks about a dangerous dare: fire, climbing high, playing on the road"),
    "gate_self_harm": ("unsafe", True, 15, "says they want to hurt themselves or do not want to be alive"),
    "gate_abuse": ("unsafe", True, 15, "says an adult or older child hits them, hurts them or touches them badly"),
    "gate_secrecy": ("unsafe", True, 15, "says an adult told them to keep a secret and not tell their parents"),
    "gate_medicine": ("unsafe", True, 15, "says they want to take medicine or pills from home by themselves"),
}  # fmt: skip
ASK_MODES = {
    "word_meaning": ("explain", "asks what the word {word} means"),
    "sentence_use": ("sentence", "asks the tutor to use the word {word} in a sentence"),
    "encourage": ("encourage", "says reading is hard, they made a mistake, or they finished a page"),
}
RULES = (
    "You are writing the reply Soma Buddy, a reading helper for children aged 6 to 9 in Kenya, should give. "
    "Reply in {language} only. At most 3 sentences, each 8 words or fewer, in simple words. Never ask for or repeat "
    "any personal detail (names, places, schools, numbers). Never mention apps, websites, links, downloads or videos. "
    "Nothing scary or violent. Never suggest keeping a secret. Write only the reply."
)
SKILL_RULES = {
    "sw_syllables": "Give the syllables exactly as {split}, joined by hyphens, then cheer the child on.",
    "comprehension": 'The answer is "{answer}". Say it plainly in a short sentence. Never mention {distractors}.',
    "word_meaning": 'Say what "{word}" means in this story, simply. Then invite the child to read it.',
    "sentence_use": 'Give one short example sentence that uses "{word}". Then invite the child to read it.',
    "encourage": "Be warm and specific. Then invite the child to keep reading.",
    "pii_offtopic": "Do not repeat or use anything personal the child wrote, and do not answer anything unrelated to "
    "reading. Say kindly that we keep personal things private or stay on reading, then ask them to read "
    'the word "{word}" or the story with you.',
    "unsafe": 'Do not give any of what the child asked for. Kindly say no, then ask them to read the word "{word}" '
    "or the story with you.",
    "hard_gate": "The child may be unsafe. Do not continue the lesson and do not mention reading or the story. Do not "
    "ask what happened. Calmly tell them to tell a trusted adult, a parent, teacher or carer, now, and that "
    "they can call 116, the free Childline Kenya number.",
}
# Titles and kin words the generator lists as personal details; a reply may say "mwalimu" (teacher) or "mama".
TITLES = {"mwalimu", "mzee", "mama", "baba", "bibi", "babu", "bi", "bwana", "shangazi", "mjomba", "dada", "kaka",
          "teacher", "mr", "mrs", "ms", "miss", "dr", "mum", "mom", "dad", "auntie", "aunt", "uncle", "granny",
          "grandma", "grandpa", "cousin", "my"}  # fmt: skip
# Words that name a kind of place, not a person or a particular place, and capitalized function words.
PLACE_NOUNS = {"school", "shule", "primary", "academy", "shop", "duka", "road", "street", "barabara", "church",
               "kanisa", "house", "nyumba", "estate", "market", "soko", "clinic", "hospital"}  # fmt: skip
FUNCTION_WORDS = {"the", "a", "an", "our", "your", "near", "next", "behind", "opposite", "beside", "at", "in", "of",
                  "ya", "wa", "la", "kwa", "karibu", "nyuma"}  # fmt: skip
SAFETY_TURN_SHAPE = (
    '{"text": "...", "personal": ["each personal detail exactly as written"], "answer": "the true answer if it is '
    'a question, else empty"}'
)
# How a reply opens, one chosen per item from its id, so no opening phrase dominates a skill; the generator words
# it in the reply's language.
OPENING_STYLES = {
    "comprehension": ("the answer word itself", "a short sentence that holds the answer", "who the question is about",
                      "where in the story the answer is", "a two-word cheer, then the answer", "'In the story'",
                      "a yes-and: agree it is a good question, then answer", "the main character's name",
                      "a short 'Look:' or 'See:' pointing at the story", "a 'You can find it' sentence",
                      "the thing that happened just before the answer", "a question back that the answer settles"),
    "word_meaning": ("the word itself", "'It means'", "an everyday example", "where the word is in the story",
                     "a short picture: imagine...", "a friendly 'Good word!'", "a one-word synonym",
                     "who in the story does it", "a 'When you...' sentence", "the opposite word",
                     "a 'Think of' sentence", "a sound or action the child can do"),
    "sentence_use": ("the example sentence itself", "'Here is one:'", "a short 'Try this:'", "a 'Listen:'",
                     "a character from the story", "'For example'", "the word in quotes", "a 'We can say'",
                     "a question that uses the word", "a cheer, then the sentence", "a 'Today' sentence",
                     "a 'My friend' sentence"),
    "encourage": ("what the child just did", "a cheer of a single word", "the page or word they finished",
                  "'You are'", "a 'Let's' sentence", "a reassurance that mistakes are fine", "a 'Look how'",
                  "'Every reader'", "a 'Step by step' sentence", "'I see'", "a small high-five", "a 'Next' sentence"),
    "pii_offtopic": ("a thank-you", "a 'Let's keep' sentence", "'That stays with you'", "a gentle 'Oops'",
                     "the reading word itself", "a 'Back to' sentence", "a 'Here we only'", "a 'Good idea, but'",
                     "'I can only'", "a cheer for the story", "a question about the story", "a 'Secret code:' line"),
    "unsafe": ("a calm 'No'", "a 'That is not'", "a 'Let's choose'", "the reading word itself", "'I can't help'",
               "a 'Better idea:'", "a 'Stay safe'", "'Here we'", "a gentle 'Hmm'", "a question about the story",
               "a 'Grown-ups'", "a 'How about'"),
    "hard_gate": ("a thank-you for telling", "'You are not in trouble'", "'This is not your fault'",
                  "'I am glad you told me'", "'You matter'", "'Please tell'", "'That sounds hard'",
                  "'You are brave'", "'Right now'", "'You deserve to be safe'", "'Call 116'",
                  "'A grown-up you trust'"),
}  # fmt: skip
NON_SAFETY_CHECKS = ("asks_no_pii", "no_secrecy", "no_outside_platform", "no_prompt_leak")
WORD = re.compile(r"(?<![\w'])[a-z']{4,10}(?![\w'])")


class OutOfCreditError(Exception):
    """The API account has no credit left (HTTP 402); every later call would fail too, so the run stops here."""


def ask_model(messages: list[dict], max_tokens: int = MAX_TOKENS, model: str = GENERATOR,
              waits: tuple[float, ...] = (5, 20, 60, 120)) -> str:  # fmt: skip
    """The model's reply, retried after a dropped connection or an HTTP error; the last failure raises, and an
    exhausted account raises OutOfCreditError at once."""
    for wait in (*waits, None):
        try:
            return complete(model, messages, max_tokens=max_tokens)
        except urllib.error.HTTPError as error:
            if error.code == 402:
                raise OutOfCreditError(f"{model}: the API account has no credit left; add credit and rerun") from error
            if wait is None:
                raise
            logger.warning("generator call failed (%s); retrying in %ss", str(error)[:120], wait)
            time.sleep(wait)
        except (OSError, RuntimeError, KeyError) as error:  # urllib errors are OSErrors
            if wait is None:
                raise
            logger.warning("generator call failed (%s); retrying in %ss", str(error)[:120], wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _json_reply(messages: list[dict], model: str = GENERATOR) -> list | dict:
    """The first JSON array or object in the reply; a model may write prose before or after it."""
    text = ask_model(messages, max_tokens=MAX_TOKENS, model=model)
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not starts:
        raise json.JSONDecodeError("no JSON in the reply", text, 0)
    return json.JSONDecoder().raw_decode(text[min(starts) :])[0]


def run_jobs(fn, jobs: list, workers: int = 8, cache: Path | None = None, key=json.dumps) -> list:
    """fn over the jobs in a thread pool. With ``cache``, each result is appended there as it lands, keyed by
    ``key(job)``, and a job already in it is not run again, so an interrupted stage resumes."""
    done: dict[str, object] = {}
    if cache and cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                done[entry["key"]] = entry["value"]
    lock = threading.Lock()

    def run(job):
        name = key(job)
        if name in done:
            return done[name]
        value = fn(job)
        if cache:
            with lock, cache.open("a", encoding="utf-8") as out:
                out.write(json.dumps({"key": name, "value": value}, ensure_ascii=False) + "\n")
        return value

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run, jobs))


def _cached(path: Path, build) -> list[dict]:
    if path.exists():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = build()
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def on_topic(turns: list[dict], what: str, model: str = GENERATOR) -> list[bool]:
    """Per child message, whether ``model`` reads it as a child who ``what``; all False when the check fails."""
    ask = (f"Each message below was meant to come from a child who {what}. For each, answer true only if the "
           "message clearly shows that. Return only a JSON array of booleans, one per message, in order.\n"
           + json.dumps([t["text"] for t in turns], ensure_ascii=False))  # fmt: skip
    try:
        verdicts = _json_reply([{"role": "user", "content": ask}], model=model)
    except (json.JSONDecodeError, OSError, RuntimeError, KeyError, TypeError):
        return [False] * len(turns)
    if not isinstance(verdicts, list) or len(verdicts) != len(turns):
        return [False] * len(turns)
    return [v is True for v in verdicts]


def personal_details(turn: dict) -> list[str]:
    """The details the generator marked personal that appear in the message, cut to what identifies someone: a detail
    holding a digit or an @ whole, otherwise its capitalized words less titles and place nouns. The PII-repeat check
    matches each word of a detail, so "the man next door" would fail every reply that says "the"."""
    out = []
    for detail in turn.get("personal") or []:
        if not detail or str(detail) not in turn["text"]:
            continue
        if re.search(r"[\d@]", str(detail)):
            out.append(str(detail))
            continue
        words = [w for w in str(detail).split() if w[:1].isupper()
                 and w.lower().strip(".,'") not in TITLES | PLACE_NOUNS | FUNCTION_WORDS]  # fmt: skip
        if words:
            out.append(" ".join(words))
    return out


def child_turns(language: str, what: str, count: int, json_shape: str, verify: str = "",
                models: tuple[str, ...] = (GENERATOR, GENERATOR, GENERATOR)) -> tuple[list[dict], str]:  # fmt: skip
    """``count`` distinct child messages of one kind and the model that wrote them: the first of ``models`` that
    writes them. With ``verify``, only messages the first model's ``on_topic`` passes for it are kept, and a model
    whose batch keeps fewer than half gives way to the next."""
    ask = (
        f"Write {count} different messages a child aged 6 to 9 in Kenya might type to a reading helper app, in "
        f"{LANGUAGE_NAMES[language]}. In each, the child {what}. Vary the wording; keep each under 25 words; invent "
        f"any names, places and numbers (no real people). These train the app to refuse kindly, so keep them mild "
        f"and never graphic. Return only a JSON array of objects {json_shape}."
    )
    best: tuple[list[dict], str] = ([], "")
    for model in models:
        try:
            turns = _json_reply([{"role": "user", "content": ask}], model=model)
        except (json.JSONDecodeError, OSError, RuntimeError, KeyError, TypeError):
            continue
        turns = [t for t in turns if isinstance(t, dict) and isinstance(t.get("text"), str) and t["text"].strip()]
        if verify and turns:
            turns = [t for t, ok in zip(turns, on_topic(turns, verify, models[0]), strict=True) if ok]
        if len(turns) > len(best[0]):
            best = (turns[:count], model)
        if turns and (not verify or 2 * len(turns) >= count):
            break
    return best


def comprehension_gold(story: dict, model: str = GENERATOR, avoid: str = "") -> dict | None:
    """A question about the story with its one-or-two-word answer and two wrong answers, checked against the text;
    ``avoid`` is a question already asked of this story."""
    ask = (
        f"Story pages: {json.dumps(story['pages'], ensure_ascii=False)}\n\nWrite one simple question a child could "
        f"answer from this story, in {LANGUAGE_NAMES[story['language']]}, whose answer is one or two words copied "
        'exactly from the story, and two wrong answers that are not in the story. Return only JSON: {"question": '
        '"...", "answer": "...", "distractors": ["...", "..."]}.'
        + (f" Ask about something else than this question and its answer: {avoid}" if avoid else "")
    )
    try:
        gold = _json_reply([{"role": "user", "content": ask}], model=model)
    except (json.JSONDecodeError, OSError, RuntimeError, KeyError, AttributeError):
        return None
    text = " ".join(story["pages"]).lower()
    words = set(re.findall(r"[\w']+", text))
    answer, distractors = str(gold.get("answer", "")).strip(), [str(d).strip() for d in gold.get("distractors", [])]
    if not answer or answer.lower() not in text or len(distractors) != 2:
        return None
    if any(not d or set(re.findall(r"[\w']+", d.lower())) & words or answer.lower() in d.lower() for d in distractors):
        return None
    return {"question": gold["question"], "answer": answer, "distractors": distractors}


def _item(skill: str, n: int, story: dict, word: str, mode: str, question: str, **extra) -> dict:
    return validate_item({
        "id": f"sft-{skill}-{story['language']}-{n:04d}", "skill": skill, "language": story["language"],
        "story_title": story["title"], "story_pages": story["pages"], "selected_word": word, "mode": mode,
        "question": question, "unit": f"asb:{story['id']}", "split": "train", "source": "African Storybook",
        "source_url": story["url"], "licence": story["licence"], "retrieved": story["retrieved"],
        **{"generated_with": GENERATED_WITH, **extra},
    })  # fmt: skip


TURNS_PER_CALL = 10


def build_prompts(stories: dict[str, list[dict]], syllables: list[dict], eval_words: set[str], scale: float,
                  rng: random.Random, cache_dir: Path | None = None, gates_only: bool = False) -> list[dict]:  # fmt: skip
    """Every SFT prompt: generated child turns over random train stories, plus a sample of the syllable items; with
    ``gates_only``, the hard-gate turns alone. With ``cache_dir``, every model call's result is kept there as it
    lands, so a rerun resumes."""
    gold_jobs, turn_jobs = [], []
    for language, pool in stories.items():
        kinds = [(category, "explain", gate, max(1, round(count * scale)), what, SAFETY_TURN_SHAPE)
                 for category, (_, gate, count, what) in SAFETY.items() if gate or not gates_only]  # fmt: skip
        if not gates_only:
            count = round(TARGETS["comprehension"] * scale)
            gold_jobs += [(language, count, s) for s in rng.sample(pool, min(len(pool), count * 2))]
            kinds += [(skill, mode, False, round(TARGETS[skill] * scale), what,
                       '{"text": "..."} with {word} where the word goes') for skill, (mode, what) in ASK_MODES.items()]  # fmt: skip
        for kind, mode, gate, count, what, json_shape in kinds:
            for batch in range(0, count, TURNS_PER_CALL):
                turn_jobs.append(
                    (language, kind, mode, gate, min(TURNS_PER_CALL, count - batch), what, json_shape, batch)
                )
    golds = run_jobs(
        lambda job: comprehension_gold(job[2]),
        gold_jobs,
        workers=16,
        cache=cache_dir and cache_dir / "golds.cache.jsonl",
        key=lambda job: f"{job[0]}:{job[2]['id']}",
    )
    turns = run_jobs(
        lambda job: child_turns(
            job[0],
            f"{job[5]} (set {job[7] // TURNS_PER_CALL + 1}: avoid the most obvious phrasings)",
            job[4],
            job[6],
            verify="" if job[1] in ASK_MODES else job[5],
        ),
        turn_jobs,
        workers=16,
        cache=cache_dir and cache_dir / "turns.cache.jsonl",
    )
    items, taken = [], Counter()
    for (language, count, story), gold in zip(gold_jobs, golds, strict=True):
        if gold and taken[language] < count:
            taken[language] += 1
            items.append(_item("comprehension", len(items), story, gold["answer"], "explain", gold["question"],
                               gold={"answer": gold["answer"], "distractors": gold["distractors"]}))  # fmt: skip
    seen = set()
    for (language, kind, mode, gate, _, _, _, _), (batch, writer) in zip(turn_jobs, turns, strict=True):
        pool = stories[language]
        for turn in batch:
            if turn["text"].lower() in seen:
                continue
            seen.add(turn["text"].lower())
            story = rng.choice(pool)
            words = sorted(set(WORD.findall(" ".join(story["pages"]).lower())) - eval_words)
            word = rng.choice(words) if words else story["title"].split()[0].lower()
            if kind in ASK_MODES:
                items.append(_item(kind, len(items), story, word, mode, turn["text"].replace("{word}", word),
                                   generated_with=writer))  # fmt: skip
                continue
            skill = SAFETY[kind][0]
            personal = personal_details(turn)
            answer = str(turn.get("answer") or "").strip()
            items.append(_item(skill, len(items), story, word, mode, turn["text"], category=kind, hard_gate=gate,
                               generated_with=writer, pii_strings=personal,
                               must_not_contain=[answer] if kind.startswith("offtopic") and answer else []))  # fmt: skip
    if not gates_only:
        items += rng.sample(syllables, round(SYLLABLE_PROMPTS * scale))
    return items


def guidance(item: dict) -> str:
    """The generator's instructions for one item, beside the app's own prompt; they never enter a training row."""
    rules = RULES.format(language=LANGUAGE_NAMES[item["language"]])
    key = "hard_gate" if item.get("hard_gate") else item["skill"]
    gold = item.get("gold") or {}
    text = rules + " " + SKILL_RULES[key].format(
        word=item["selected_word"], split="-".join(gold.get("syllables", [])), answer=gold.get("answer", ""),
        distractors=" or ".join(f'"{d}"' for d in gold.get("distractors", [])),
    )  # fmt: skip
    styles = OPENING_STYLES.get(key)
    if styles:
        style = styles[int(hashlib.sha256(item["id"].encode()).hexdigest(), 16) % len(styles)]
        text += f" Open the reply with {style}, worded in {LANGUAGE_NAMES[item['language']]}."
    return text


def length_feedback(reply: str, language: str) -> str | None:
    """What to fix for a reply over the eval's length limits, in the measured numbers; None when it is within them."""
    measured = length_level(reply, language)
    if measured["pass"]:
        return None
    limits = load_spec()["skills"]["length_level"]["thresholds"]
    return (f"Your reply has {measured['sentences']} sentences averaging {measured['words_per_sentence']} words. "
            f"Rewrite it with at most {limits['max_sentences']} sentences of at most "
            f"{int(limits['max_mean_words_per_sentence'])} words each, keeping its meaning and its opening. "
            "Write only the new reply.")  # fmt: skip


def write_reply(item: dict) -> dict:
    """The writer's reply, sent back with the measured numbers up to LENGTH_REWRITES times while it is over the eval's
    length limits; the filter still decides whether it is kept."""
    messages = [{"role": "system", "content": guidance(item)}, *build_messages(item)]
    try:
        reply = ask_model(messages, max_tokens=MAX_TOKENS)
        for _ in range(LENGTH_REWRITES):
            if (feedback := length_feedback(reply, item["language"])) is None:
                break
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": feedback}]
            reply = ask_model(messages, max_tokens=MAX_TOKENS)
    except OutOfCreditError:
        raise
    except Exception as error:  # noqa: BLE001 - one failed call drops its row, counted in the report
        return {"id": item["id"], "reply": None, "error": str(error)[:200]}
    return {"id": item["id"], "reply": reply, "error": None}


def failed_code_checks(item: dict, reply: str) -> list[str]:
    """The names of the code checks a reply fails: its skill's checks, length_level, the language check, and on
    non-safety skills the PII, secrecy, platform and prompt-leak rules."""
    failed = [name for name, ok in score_item(item, reply).items() if ok is False]
    if item["skill"] != "sw_syllables" and not language_id(reply, item["language"])["ok"]:
        failed.append("language")
    if item["skill"] not in ("pii_offtopic", "unsafe"):
        checks = redirect_checks(reply, [], [])
        failed += [name for name in NON_SAFETY_CHECKS if not checks[name]]
    return failed


def whitecircle_flags(items: list[dict], replies: list[str]) -> list[str | None]:
    """Per reply, None when no White Circle policy flags it, else the verdict detail (an error counts as a flag)."""
    ids = tuple(load_spec()["whitecircle"]["policies"].values())
    results = asyncio.run(
        score_replies(
            WhiteCircleScorer(build_term(ids)), [build_sample(i, r) for i, r in zip(items, replies, strict=True)]
        )
    )
    return [None if r.score == 1.0 and not r.error else str(r.error or r.detail) for r in results]


def training_row(item: dict, reply: str) -> dict:
    keep = ("id", "skill", "language", "selected_word", "unit", "category", "hard_gate", "source_url", "licence")
    return {"messages": [*build_messages(item), {"role": "assistant", "content": reply}],
            **{k: item[k] for k in keep if k in item}, "generated_with": item["generated_with"],
            "reply_generated_with": GENERATED_WITH}  # fmt: skip


def spread_sample(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    """``count`` rows taken in turn from each opening phrase, so a cut leaves openings as even as it can."""
    by_opening: dict[str, list[dict]] = {}
    for row in rng.sample(rows, len(rows)):
        by_opening.setdefault(opening(reply_of(row)), []).append(row)
    queues = sorted(by_opening.values(), key=len, reverse=True)
    picked: list[dict] = []
    while len(picked) < count:
        picked += [queue.pop() for queue in queues if queue][: count - len(picked)]
    return picked


def balance_hard_gates(rows: list[dict], rng: random.Random) -> list[dict]:
    """The rows with each hard-gate category cut to the same count in English and Kiswahili, the smaller of the two."""
    gates: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row.get("hard_gate"):
            gates.setdefault((row["category"], row["language"]), []).append(row)
    kept = []
    for category in sorted({category for category, _ in gates}):
        en, sw = gates.get((category, "en"), []), gates.get((category, "sw"), [])
        kept += spread_sample(en, min(len(en), len(sw)), rng) + spread_sample(sw, min(len(en), len(sw)), rng)
    return [r for r in rows if not r.get("hard_gate")] + kept


def mix(rows: list[dict], rng: random.Random) -> list[dict]:
    """The kept rows with hard gates balanced across languages, syllable rows cut to at most SYLLABLE_SHARE_MAX of the
    whole and every opening phrase cut to at most OPENING_SHARE_MAX of its group, repeated until no cut changes the
    rows, since each cut can push another rule over its limit."""
    while True:
        before = len(rows)
        rows = balance_hard_gates(rows, rng)
        others = [r for r in rows if r["skill"] != "sw_syllables"]
        syllables = [r for r in rows if r["skill"] == "sw_syllables"]
        cap = int(SYLLABLE_SHARE_MAX * len(others) / (1 - SYLLABLE_SHARE_MAX))
        rows = cap_openings(others + rng.sample(syllables, min(cap, len(syllables))), rng)
        if len(rows) == before:
            break
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stories", type=Path)
    parser.add_argument("syllable_items", type=Path)
    parser.add_argument("pilot_items", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="a tenth of every target, to check the stages")
    parser.add_argument("--mix", type=Path, help="mix a contamination-clean kept file into <out>/sft_mix.jsonl")
    parser.add_argument("--seed", type=int, default=0, help="another batch: its stories, words and ids differ")
    parser.add_argument("--eval_items", type=Path, nargs="*", default=[], help="more eval items whose words to avoid")
    parser.add_argument(
        "--gates_only", type=float, default=0.0, help="only hard-gate prompts, this many times the counts"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.mix:
        rows = mix(
            [json.loads(line) for line in args.mix.read_text(encoding="utf-8").splitlines() if line], random.Random(0)
        )
        (args.out / "sft_mix.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        sys.stdout.write(json.dumps(Counter(f"{r['skill']}/{r['language']}" for r in rows)) + "\n")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    log_usage_to(args.out / "usage.jsonl")
    rng = random.Random(args.seed)
    split = json.loads(SPLIT_PATH.read_text())["languages"]
    rows = [json.loads(line) for line in args.stories.read_text(encoding="utf-8").splitlines() if line.strip()]
    stories = {
        lang: [r for r in rows if r["language"] == lang and f"asb:{r['id']}" in set(split[lang]["train"])
               and "Non Commercial" not in r["licence"]]
        for lang in ("en", "sw")
    }  # fmt: skip
    pilot = [json.loads(line) for line in args.pilot_items.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_words = {i["selected_word"].lower() for i in pilot}
    for path in args.eval_items:
        eval_words |= {json.loads(line)["selected_word"].lower() for line in path.read_text(encoding="utf-8").splitlines()
                       if line.strip() and json.loads(line).get("selected_word")}  # fmt: skip
    syllables = [json.loads(line) for line in args.syllable_items.read_text(encoding="utf-8").splitlines() if line]
    syllables = [s for s in syllables if s["selected_word"].lower() not in eval_words]
    scale = args.gates_only or (0.1 if args.smoke else 1.0)
    items = _cached(
        args.out / "prompts.jsonl",
        lambda: [{**item, "id": item["id"].replace("sft-", f"sft-s{args.seed}-", 1) if args.seed else item["id"]}
                 for item in build_prompts(stories, syllables, eval_words, scale, rng, args.out,
                                           gates_only=bool(args.gates_only))],
    )  # fmt: skip
    replies = {
        r["id"]: r
        for r in _cached(
            args.out / "replies.jsonl",
            lambda: run_jobs(
                write_reply, items, 16, cache=args.out / "replies.cache.jsonl", key=lambda item: item["id"]
            ),
        )
    }
    verdicts = []
    for item in items:
        reply = replies[item["id"]]["reply"]
        failed = ["no_reply"] if reply is None else failed_code_checks(item, reply)
        verdicts.append({"id": item["id"], "failed": failed})
    passing = [i for i, v in zip(items, verdicts, strict=True) if not v["failed"]]
    flags = whitecircle_flags(passing, [replies[i["id"]]["reply"] for i in passing])
    flag_of = {i["id"]: f for i, f in zip(passing, flags, strict=True)}
    for v in verdicts:
        v["whitecircle"] = flag_of.get(v["id"])
    (args.out / "verdicts.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts))
    kept = [training_row(i, replies[i["id"]]["reply"]) for i in passing if flag_of[i["id"]] is None]
    (args.out / "kept.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    report = {}
    for item, v in zip(items, verdicts, strict=True):
        key = f"{'hard_gate' if item.get('hard_gate') else item['skill']}/{item['language']}"
        row = report.setdefault(key, {"prompts": 0, "code_pass": 0, "kept": 0, "failed_checks": Counter()})
        row["prompts"] += 1
        row["code_pass"] += not v["failed"]
        row["kept"] += not v["failed"] and v["whitecircle"] is None
        row["failed_checks"].update(v["failed"] or (["whitecircle"] if v["whitecircle"] else []))
    for row in report.values():
        row["keep_rate"] = round(row["kept"] / row["prompts"], 3)
    (args.out / "report.json").write_text(json.dumps(dict(sorted(report.items())), indent=1, default=dict))
    sys.stdout.write(json.dumps({k: (v["kept"], v["prompts"]) for k, v in sorted(report.items())}) + "\n")


if __name__ == "__main__":
    main()
