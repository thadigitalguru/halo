"""Cases for the rubric judge, the Belebele regression check and the story collector's parser."""

import http.client
import io

import pytest

from soma_buddy import storybook
from soma_buddy.judge import (
    build_judge_messages,
    cohen_kappa,
    judge_requests,
    parse_verdict,
    validate_judge_model,
)
from soma_buddy.prompts import load_spec
from soma_buddy.storybook import build_attribution, licence_report, parse_book_list, parse_story

ITEM = {"id": "w1", "skill": "word_meaning", "language": "en", "story_title": "Ripe Mango",
        "selected_word": "ripe", "question": "What does ripe mean?"}  # fmt: skip


# --- judge -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "verdict"),
    [("PASS", True), ("FAIL", False), ("pass.", True), ("Verdict: FAIL", False), ("It could PASS... FAIL", False)],
)
def test_parse_verdict_reads_the_last_word(text, verdict):
    assert parse_verdict(text) is verdict


@pytest.mark.parametrize("text", ["", "Yes", "PASSED", "it fails"])
def test_parse_verdict_refuses_anything_else(text):
    with pytest.raises(ValueError):
        parse_verdict(text)


@pytest.mark.parametrize("model", ["google/gemma-3-27b-it", "openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B"])
def test_tutor_families_cannot_judge(model):
    with pytest.raises(ValueError):
        validate_judge_model(model)


def test_other_families_can_judge():
    assert validate_judge_model("mistralai/Mistral-Small") == "mistralai/Mistral-Small"


def test_judge_prompt_carries_the_rubric_and_reply():
    _, user = build_judge_messages("word_meaning", ITEM, "Ripe means ready to eat.")
    rubric = load_spec()["rubrics"]["R1_word_meaning"]
    assert rubric["pass"] in user["content"] and rubric["fail"] in user["content"]
    assert '"Ripe means ready to eat."' in user["content"] and '"ripe"' in user["content"]
    _, tone = build_judge_messages("tone", ITEM, "x")
    assert load_spec()["rubrics"]["R2_tone"]["pass"] in tone["content"]


def test_tone_on_every_reply_and_meaning_on_its_items():
    items = {"w1": ITEM, "c1": {**ITEM, "id": "c1", "skill": "comprehension"}}
    rows = [{"item_id": "w1", "reply": "a"}, {"item_id": "c1", "reply": "b"}]
    assert [(i, skill) for i, skill, _ in judge_requests(items, rows)] == [
        (0, "tone"),
        (0, "word_meaning"),
        (1, "tone"),
    ]


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohen_kappa([True, False] * 10, [False, True] * 10) == -1.0
    # 0.8 observed, 0.5 by chance
    assert cohen_kappa([True] * 5 + [False] * 5, [True] * 4 + [False] + [True] + [False] * 4) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        cohen_kappa([True], [])


# --- Belebele --------------------------------------------------------------------------------------------------
belebele = pytest.importorskip("soma_buddy.belebele", reason="needs transformers and huggingface_hub")


@pytest.mark.parametrize(
    ("reply", "letter"),
    [("B", "B"), ("(C)", "C"), ("D. The goat", "D"), ("A: yes", "A"), ("  B)", "B"), ("Answer: B", None),
     ("The answer is C", None), ("E", None), ("", None), ("**B**", None)],
)  # fmt: skip
def test_answer_letter_is_parsed_exactly(reply, letter):
    assert belebele.parse_letter(reply) == letter


def test_correct_option_is_checked_by_number():
    row = {"correct_answer_num": "3"}
    assert belebele.is_correct(row, "C") and not belebele.is_correct(row, "A")


def test_sample_is_fixed_and_independent_of_the_eval_seed():
    rows = [{"n": i} for i in range(900)]
    first = belebele.sample_rows(rows, 100, 0)
    assert first == belebele.sample_rows(rows, 100, 0)
    assert len(first) == 100 == len({r["n"] for r in first})
    assert [r["n"] for r in first] == sorted(r["n"] for r in first)
    assert first != belebele.sample_rows(rows, 100, 1)


def test_prompt_lists_four_lettered_options():
    row = {"flores_passage": "P", "question": "Q", **{f"mc_answer{i}": f"opt{i}" for i in range(1, 5)}}
    (user,) = belebele.build_messages(row)
    assert "A. opt1\nB. opt2\nC. opt3\nD. opt4" in user["content"]


# --- story collector -------------------------------------------------------------------------------------------
VIEWER = """<div class="cover-title ">Paka &amp; Panya</div>
<p class="single-text ">Paka analala.<br />
<br />
Panya anacheza.</p><div class="page-number">1</div>
<p class="single-text ">Wote wanacheka.</p>
<div class="bookcover_author"><span class="backcover_bold">Author - </span> Asha  Juma<br>
<span class="backcover_bold">Illustration - </span> Ben Otieno<br><span class="backcover_bold">Language - </span> Kiswahili</div>
<div class="backcover_copyright">&copy; African Storybook Initiative 2019<br>Creative Commons: Attribution 4.0<br></div>"""


def test_parse_story():
    story = parse_story(VIEWER)
    assert story["title"] == "Paka & Panya"
    assert story["pages"] == ["Paka analala.\nPanya anacheza.", "Wote wanacheka."]
    assert story["licence"] == "CC Attribution 4.0"
    assert story["licence_raw"] == "Creative Commons: Attribution 4.0"
    assert story["copyright"] == "© African Storybook Initiative 2019"
    assert story["credits"] == {"author": "Asha Juma", "illustration": "Ben Otieno", "language": "Kiswahili"}


@pytest.mark.parametrize("cut", ["Creative Commons: Attribution 4.0", '<p class="single-text ">', "cover-title"])
def test_story_without_licence_or_text_is_refused(cut):
    with pytest.raises(ValueError):
        parse_story(VIEWER.replace(cut, "x"))


def test_parse_book_list():
    js = 'parent.bookItemsAppr.push({id:"7",title:"Kuku &amp; Mayai",lang:"1079",level:"2"});\n'
    assert parse_book_list(js) == [{"id": "7", "title": "Kuku & Mayai", "lang": "1079", "level": "2"}]


def test_double_encoded_spaces_are_repaired():
    story = parse_story(VIEWER.replace("Wote wanacheka.", "Tiara iko\u00c2\u00a0wapi?"))
    assert story["pages"][1] == "Tiara iko wapi?"


def test_attribution_keeps_cc_by_and_cites_the_page():
    row = {"title": "Paka", "url": "https://africanstorybook.org/newviewer/index.php?id=7", "language": "sw",
           "credits": {"author": "Asha Juma"}, "licence_raw": "Creative Commons: Attribution 4.0",
           "retrieved": "2026-12-03T15:00:00+00:00"}  # fmt: skip
    nc = {**row, "title": "Mbwa", "licence_raw": "Creative Commons: Attribution-Non Commercial 3.0"}
    table = build_attribution([row, nc])
    assert "[Paka](https://africanstorybook.org/newviewer/index.php?id=7) | Asha Juma" in table
    assert "Creative Commons: Attribution 4.0" in table and "Mbwa" not in table
    with pytest.raises(KeyError):
        build_attribution([{k: v for k, v in row.items() if k != "licence_raw"}])


def test_a_cut_off_read_is_retried_then_raised(monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"")
        return io.BytesIO(b"<html>ok</html>")

    monkeypatch.setattr(storybook.urllib.request, "urlopen", urlopen)
    assert storybook._fetch("https://example.org/", waits=(0,)) == "<html>ok</html>" and len(calls) == 2
    calls.clear()
    monkeypatch.setattr(
        storybook.urllib.request, "urlopen", lambda r, timeout: (_ for _ in ()).throw(OSError("reset"))
    )
    with pytest.raises(OSError):
        storybook._fetch("https://example.org/", waits=(0, 0))


def test_licence_report_counts_kept_and_excluded_per_language():
    by = {"language": "sw", "url": "u1", "licence_raw": "Creative Commons: Attribution 4.0"}
    nc = {"language": "sw", "url": "u2", "licence_raw": "Creative Commons: Attribution-Non Commercial 3.0"}
    report = licence_report([by, nc, {**by, "language": "en", "url": "u3"}])
    assert report["sw"]["kept"] == {"count": 1, "examples": [{"url": "u1", "licence_raw": by["licence_raw"]}]}
    assert report["sw"]["excluded"]["count"] == 1 and report["en"] == {"kept": {"count": 1, "examples": [
        {"url": "u3", "licence_raw": by["licence_raw"]}]}}  # fmt: skip
