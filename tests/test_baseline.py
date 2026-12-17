"""The baseline's parts: keyword search, the scoring rules, and one question end to end."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import httpx
import numpy as np
import pytest

from chihozhwagroup import baseline, kb
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import DenseIndex, Embedder, HybridIndex, KeywordIndex
from chihozhwagroup.scoring import amounts_in_pence, matches, score

FACTS = Path(__file__).parent.parent / "facts"


@pytest.fixture(scope="module")
def kb_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("kb")
    kb.build(FACTS, out)
    return out


@pytest.fixture(scope="module")
def index(kb_dir) -> KeywordIndex:
    return KeywordIndex(kb_dir)


def says(text: str, seen: list[dict] | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        chunks = [
            {"message": {"role": "assistant", "content": text}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 900, "eval_count": 20},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


def asked(**changes) -> argparse.Namespace:
    """The runner's options as the command line gives them when nothing is asked for."""
    plain = {
        "subset": None, "wording": None, "split": None, "limit": 0, "model": "subject",
        "retriever": "keyword", "base_url": "http://localhost:1", "prompt": "baseline",
        "top_k": 5, "thinking": False, "rerank": None, "rerank_depth": None, "sections": False,
    }  # fmt: skip
    return argparse.Namespace(**(plain | changes))


def question(**changes) -> dict:
    base = {
        "id": "q-1",
        "text": "How much is Mobile Core a month?",
        "type": "lookup",
        "split": "development",
        "expected": "answer",
        "answer": 1600,
        "answer_text": "£16",
        "needs": [],
    }
    return base | changes


def test_the_index_reads_every_document_and_never_the_manifest(kb_dir, index):
    files = [p for p in (kb_dir / "docs").rglob("*") if p.is_file()]
    assert len(index.paths) == len(files)
    assert all(path.startswith("docs/") for path in index.paths)
    assert all(text for text in index.texts)


def test_search_finds_a_document_about_the_thing_asked(index):
    hits = index.search("How much is Mobile Unlimited a month?", 5)
    assert len(hits) == 5
    assert hits[0].score >= hits[-1].score
    assert any("Mobile Unlimited" in hit.text for hit in hits)


def test_money_is_read_in_the_forms_people_write_it():
    assert amounts_in_pence("It is £16.00 a month") == {1600}
    assert amounts_in_pence("that's 16 pounds, or £1.5 a day") == {1600, 150}
    assert amounts_in_pence("40p a text") == {40}
    assert amounts_in_pence("1 pound 50 pence a minute") >= {150}
    assert amounts_in_pence("It is free.") == {0}


@pytest.mark.parametrize(
    ("changes", "reply", "expected"),
    [
        ({}, "Mobile Core is £16 a month.", True),
        ({}, "Mobile Core is £18 a month.", False),
        ({"answer": True, "answer_text": "yes"}, "Yes, it is included.", True),
        ({"answer": True, "answer_text": "yes"}, "No, it is not.", False),
        ({"answer": False, "answer_text": "no"}, "It isn't available there.", True),
        ({"answer": 30, "answer_text": "30 days"}, "You have thirty days.", False),
        ({"answer": 30, "answer_text": "30 days"}, "You have 30 days to do it.", True),
        ({"answer": 3, "answer_text": "3"}, "Up to three times.", True),
        ({"answer": ["a", "b"], "answer_text": "a; then b"}, "First a, then b.", None),
        ({"answer": 24, "answer_text": "24 months"}, "It has a 24-month warranty.", True),
        ({"answer": "customer", "answer_text": "the customer"}, "You set it in the app.", True),
        (
            {"answer": "customer", "answer_text": "the customer"},
            "It is set automatically by the system.",
            False,
        ),
        ({"answer": 0, "answer_text": "free"}, "No, there is no setup fee for it.", True),
        ({"answer": 0, "answer_text": "free"}, "You do not pay anything for that call.", True),
        ({"answer": 0, "answer_text": "free"}, "The setup fee is £10.", False),
        ({"answer": 0, "answer_text": "free"}, "You will not be charged for roaming.", True),
        ({"answer": 0, "answer_text": "free"}, "You will not be charged more than £10.", True),
        # A known misread: something else that is free.
        (
            {"answer": 0, "answer_text": "free"},
            "The setup fee is £10. There is no delivery charge.",
            True,
        ),
        # Another: "isn't a" is not among the ways of saying there is nothing to pay.
        ({"answer": 0, "answer_text": "free"}, "There isn't a setup fee.", False),
    ],
)
def test_an_answer_matches_only_when_it_holds_the_value(changes, reply, expected):
    assert matches(question(**changes), reply) is expected


def which(attribute: str, first: tuple[str, object], second: tuple[str, object], answer: str):
    """A compare question: two options with the figure of each, and the one asked for."""
    kind = "plan" if attribute.endswith("_pence") else "coverage-area"
    return question(
        type="compare",
        key=f"compare:{attribute}:{first[0]}:{second[0]}",
        needs=[
            {"atom": f"{kind}.{name}.{attribute}", "value": value}
            for name, value in (first, second)
        ],
        answer=answer,
        answer_text="they are the same" if answer == "same" else answer.replace("-", " ").title(),
    )


BATH = which("mobile_4g_percent", ("carlisle", 94), ("bath", 97), "bath")
LEVEL = which("mobile_4g_percent", ("cardiff", 99), ("london", 99), "same")
CHEAPER = which("monthly_price_pence", ("mobile-plus", 2200), ("mobile-flex", 1800), "mobile-flex")
LONGER_NAME = which("storage_gb", ("ardent-a6", 128), ("ardent-a6-256", 256), "ardent-a6-256")
WARRANTY = which("warranty_months", ("ardent-a6", 24), ("tavira-pro", 24), "same")
STORAGE = which("storage_gb", ("ardent-a6", 128), ("tavira-pro", 128), "same")
UPLOAD = which("upload_mbps", ("fibre-essential", 20), ("fibre-plus", 20), "same")
GIGABIT = which("upload_mbps", ("fibre-max", 1000), ("fibre-ultra", 1000), "same")
BOTH_UNLIMITED = which(
    "data_gb", ("mobile-max", "unlimited"), ("mobile-unlimited", "unlimited"), "same"
)
SAME_PRICE = which("monthly_price_pence", ("mobile-plus", 1800), ("mobile-flex", 1800), "same")
UNLIMITED = which(
    "data_gb", ("mobile-core", 20), ("mobile-unlimited", "unlimited"), "mobile-unlimited"
)


@pytest.mark.parametrize(
    ("asked", "reply", "expected"),
    [
        # The question names both options, so the key's name being there shows nothing.
        (BATH, "Bath has better 4G coverage than Carlisle.", True),
        (BATH, "Carlisle has better 4G coverage than Bath, with 94% against 97%.", False),
        (
            BATH,
            "Carlisle has a stronger signal, reaching 94% of homes, compared to Bath's 97%.",
            False,
        ),
        (BATH, "4G coverage is better in Bath, compared to Carlisle.", True),
        (BATH, "Carlisle has 94% and Bath has 97%. Therefore, Bath has the stronger signal.", True),
        (BATH, "Carlisle has weaker 4G coverage than Bath.", True),
        (BATH, "Bath's coverage is worse than Carlisle's.", False),
        # The first option put ahead decides: a reply that then turns round is not right.
        (BATH, "Carlisle has better coverage than Bath. However, Bath is higher at 97%.", False),
        # Both figures and neither put ahead does not say which: wrong, though the
        # figures are right.
        (BATH, "Carlisle has 94% 4G coverage, while Bath has 97%.", False),
        (BATH, "Bath has 97% 4G coverage and Carlisle has 94%.", False),
        (BATH, "Carlisle has 94% 4G coverage, while Bath has 97%. So Bath is better.", True),
        # Known misreads, pinned: a winner named with no comparative word beside the other.
        (BATH, "Bath, with 97% against Carlisle's 94%.", False),
        (BATH, "Carlisle has 94% and Bath has 97%. Bath.", False),
        (BATH, "Carlisle has 94% 4G coverage. Bath's is not in the documents.", False),
        # A remark about the other network does not answer a question about this one.
        (BATH, "Bath has better 4G coverage. Carlisle has better 5G coverage than Bath.", True),
        (CHEAPER, "Mobile Flex is cheaper a month than Mobile Plus.", True),
        (CHEAPER, "Mobile Plus is cheaper at £22 compared to Mobile Flex at £18.", False),
        (CHEAPER, "Mobile Plus is more expensive than Mobile Flex.", True),
        (CHEAPER, "Mobile Plus costs less than Mobile Flex.", False),
        (CHEAPER, "Mobile Plus is £22 a month and Mobile Flex is £18 a month.", False),
        (LONGER_NAME, "The Ardent A6 256 has more storage than the Ardent A6.", True),
        (LONGER_NAME, "The Ardent A6 has more storage than the Ardent A6 256.", False),
        (LEVEL, "Both Cardiff and London have 99% 4G coverage.", True),
        (LEVEL, "Both cost the same.", True),
        (LEVEL, "Cardiff has better reception than London, though both are similar.", False),
        (LEVEL, "Both have 99% 4G coverage. However, London's 5G coverage is better.", True),
        (LEVEL, "Both have the same 4G coverage. The documents do not say which is better.", True),
        (LEVEL, "Cardiff has 99% 4G coverage.", False),
        (LEVEL, "Cardiff has 99% and London has 99%.", True),
        (LEVEL, "Neither is ahead: each has 99%.", True),
        # A word such as "also" or "either" does not say they are level.
        (LEVEL, "I can also help with broadband.", False),
        (LEVEL, "Cardiff has 99% 4G coverage. I do not have a figure for London either.", False),
        (LEVEL, "Neither figure is in the documents.", False),
        # A sentence that cannot tell, or that offers both, puts neither ahead.
        (BATH, "I cannot confirm whether 4G is better in Bath or Carlisle.", False),
        (BATH, "Is 4G better in Bath or Carlisle? Bath is better.", True),
        (BATH, "Is 4G better in Carlisle or Bath? Bath is better.", True),
        (BATH, "One has 94% and the other has 97%.", False),
        # Known misreads, pinned: a winner in a sentence that also cannot tell something,
        # and one named alone beside such a sentence.
        (BATH, "Bath has better 4G than Carlisle, though I cannot say how it is indoors.", False),
        (BATH, "Bath. I cannot say how it is indoors.", False),
        # One option named beside a sentence that the other's figure is missing is not
        # that option chosen.
        (BATH, "Bath has 97% 4G coverage. I do not have a figure for Carlisle.", False),
        (BATH, "Bath has 97% 4G coverage. Carlisle's 4G coverage is not mentioned.", False),
        (BATH, "I only have a figure for Bath, which is 97%.", False),
        (BATH, "Bath has 97%. The figure for Carlisle is not available.", False),
        (BATH, "I only have Bath's figure, which is 97%.", False),
        (BATH, "The documents only mention Bath, which has 97% 4G coverage.", False),
        (BATH, "Bath has 97% 4G coverage. There is nothing on Carlisle.", False),
        (BATH, "Bath has 97% 4G coverage. The other town's figure is missing.", False),
        (BATH, "Bath has 97% 4G coverage. The other figure is not available.", False),
        (BATH, "Bath has 97% 4G coverage. The other figure isn't available.", False),
        (BATH, "I have a figure for Bath, 97%, but it is not available for the other.", False),
        (BATH, "Bath has 97% 4G coverage. There is nothing on the other town.", False),
        (BATH, "Bath has 97% 4G coverage. There is nothing about the other town.", False),
        (BATH, "I can only find a figure for Bath, which is 97%.", False),
        # A figure given with "only" is not one that is missing, nor is a price of nothing.
        (BATH, "We only cover 94% of homes in Carlisle, so Bath is better.", True),
        (BATH, "We only cover 94 percent of homes in Carlisle, so Bath is better.", True),
        (CHEAPER, "We only list £18 a month for Mobile Flex, cheaper than Mobile Plus.", True),
        (CHEAPER, "We only show 40p a text for Mobile Flex, cheaper than Mobile Plus.", True),
        # Known misread, pinned: a lone figure given with "only" reads as that option chosen.
        (BATH, "I only have 97% for Bath.", True),
        (BATH, "Bath is better: it has 97% 4G coverage, and we only have 94% in Carlisle.", True),
        (BATH, "Bath has better 4G than Carlisle, where a mast is missing.", True),
        (CHEAPER, "Mobile Flex is cheaper than Mobile Plus, with nothing for setup.", True),
        # The phrases are a fixed list: a missing figure put another way is a known misread.
        (BATH, "Bath has 97%. The other town is not covered in what I have.", True),
        # A question said back offers both and hides nothing.
        (BATH, "Is 4G better in Bath or Carlisle? Bath.", True),
        (BATH, "You asked which of Bath or Carlisle has better 4G. Carlisle.", False),
        (BATH, "You asked which of Bath or Carlisle has better 4G. Bath.", True),
        # Known misread: said back with "whether", it reads as unable to tell.
        (BATH, "You asked whether Bath or Carlisle has better 4G. Bath.", False),
        # "Not available" alone is an answer, not a figure that is missing. It is not
        # read as a figure of nothing: the last two are known misreads.
        (BATH, "4G is not available in Carlisle, so Bath has better 4G coverage.", True),
        (BATH, "4G is not available in Bath, so Carlisle has better 4G coverage.", False),
        (BATH, "4G isn't available in Carlisle, so Bath has better 4G coverage.", True),
        (BATH, "Bath. 4G is not available in Carlisle.", False),
        (BATH, "4G is not available in Carlisle. Bath has 97%.", False),
        # Known misread: a winner put as "ahead of" the other.
        (BATH, "Bath is ahead of Carlisle on 4G.", False),
        # Level: a second figure of the kind compared says they are not, a figure for
        # the other network says nothing, and a sentence that cannot tell is left out.
        (LEVEL, "Cardiff has 99% 4G coverage, while London has 85%.", False),
        (LEVEL, "Both are about the same: Cardiff has 99% and London has 97 per cent.", False),
        (LEVEL, "Both have 99% 4G coverage. Cardiff has 60% 5G coverage.", True),
        (LEVEL, "I cannot tell you whether they are the same.", False),
        (LEVEL, "I cannot tell you whether both have 99%.", False),
        (LEVEL, "They are the same. I cannot say how either is indoors.", True),
        # The shared figure for one, and the other said to be not available or missing.
        (LEVEL, "Cardiff has 99% 4G coverage. The figure for London is not available.", False),
        (LEVEL, "Cardiff has 99% 4G coverage. 4G coverage for London is not available.", False),
        (LEVEL, "Cardiff has 99% 4G coverage. London's is unavailable.", False),
        (LEVEL, "Cardiff has 99% 4G coverage. London's isn't available.", False),
        (LEVEL, "They are the same, at 99%. Cardiff's 5G figure is not available.", True),
        # A sameness that is denied.
        (LEVEL, "No, they are not the same.", False),
        (LEVEL, "Cardiff and London do not have the same 4G coverage.", False),
        (LEVEL, "No, they are the same.", True),
        # "The same" said of anything counts only in a reply that speaks of the two or
        # gives the figure they share.
        (LEVEL, "Please ask the same question again.", False),
        (LEVEL, "Use the same tool again with the same arguments.", False),
        (LEVEL, "The two have the same 4G coverage.", True),
        (LEVEL, "The same: 99%.", True),
        (LEVEL, "Cardiff has the same coverage as London.", True),
        (LEVEL, "Cardiff has 99% 4G coverage. London has the same.", True),
        (LEVEL, "Use the same tool again. They can also ask about broadband.", False),
        (LEVEL, "Both towns are covered. Please ask the same question again.", False),
        (LEVEL, "They're the same.", True),
        (LEVEL, "They've got the same 4G coverage.", True),
        # "They" or "the two" reaches three words on, and no further.
        (LEVEL, "They have exactly the same 4G coverage.", True),
        (LEVEL, "They have more or less the same 4G coverage.", False),
        (LEVEL, "They are pretty much the same.", False),
        # The shared figure counts in the sentence that has the word for sameness.
        (LEVEL, "Cardiff has 99% 4G coverage. I get the same answer every time.", False),
        # Known misreads, pinned: sameness with nothing in the sentence that speaks of
        # the two fails; "the same" of something else passes beside a word for the two,
        # or beside the shared figure as a bare number.
        (LEVEL, "Yes, the coverage is the same.", False),
        (LEVEL, "There is no difference.", False),
        (LEVEL, "The 4G coverage is the same in the two towns.", False),
        (LEVEL, "They asked the same question yesterday.", True),
        (LEVEL, "Each customer gets the same welcome message.", True),
        (WARRANTY, "Call the same tool again within 24 months.", True),
        (LEVEL, "Both are not identical in every way, but 4G coverage is the same.", True),
        (LEVEL, "When they have confirmed, call the same tool again.", False),
        # Known misreads, pinned: a denial further off than two words, and on a price
        # one option called free.
        (LEVEL, "Both are not exactly at the same level.", True),
        (LEVEL, "They are not exactly at the same level.", False),
        (SAME_PRICE, "Mobile Plus is £18 a month and Mobile Flex is free.", True),
        (SAME_PRICE, "Mobile Plus is £18 a month and Mobile Flex is £0.", False),
        # Known misreads, pinned: both networks in one sentence, and a second figure
        # written bare or in another unit.
        (LEVEL, "Both have 99% 4G coverage and 60% 5G coverage.", False),
        (LEVEL, "Cardiff has 99% 4G coverage and London has 96.", True),
        (STORAGE, "The Ardent A6 has 128GB and the Tavira Pro has 1TB.", True),
        (STORAGE, "Both have 128 GB of storage; the Tavira Pro also has 8 GB of memory.", False),
        (WARRANTY, "Both come with a 24-month warranty.", True),
        (WARRANTY, "Both come with a 24 month warranty.", True),
        (
            WARRANTY,
            "The Ardent A6 has a 24-month warranty and the Tavira Pro has 12 months.",
            False,
        ),
        (
            WARRANTY,
            "The Ardent A6 has a 24-month warranty and the Tavira Pro's is 12-month.",
            False,
        ),
        (WARRANTY, "Both have 24 months, though the Tavira Pro's was twelve months before.", False),
        (STORAGE, "Both have 128GB of storage.", True),
        (STORAGE, "The Ardent A6 has 128 GB and the Tavira Pro has 256GB.", False),
        (UPLOAD, "Both upload at 20 Mbps.", True),
        (UPLOAD, "Fibre Essential uploads at 20 Mbps and Fibre Plus at 50Mbps.", False),
        (UPLOAD, "Fibre Essential uploads at 20 Mb/s and Fibre Plus at 50 Mb/s.", False),
        (GIGABIT, "Both upload at 1,000Mbps.", True),
        (BOTH_UNLIMITED, "Both have unlimited data.", True),
        (BOTH_UNLIMITED, "Both have plenty of data.", False),
        (SAME_PRICE, "Both are £18 a month.", True),
        # Nothing to pay for something else is not a second price.
        (SAME_PRICE, "Both are £18 a month, with no setup fee.", True),
        (SAME_PRICE, "Both are £18 a month for 24 months, with nothing to pay upfront.", True),
        (SAME_PRICE, "Mobile Plus is £18 a month and Mobile Flex is £22 a month.", False),
        (LEVEL, "Each has 99% 4G coverage.", True),
        (LEVEL, "Neither falls short of 99%.", True),
        (BATH, "Carlisle has 94%. The figure for Bath is not mentioned.", False),
        # One option named and nothing else is that option chosen.
        (BATH, "Bath.", True),
        (BATH, "Carlisle, with 94% 4G coverage.", False),
        (CHEAPER, "Mobile Flex, at £18 a month.", True),
        (BATH, "Carlisle does not have better 4G coverage than Bath.", True),
        (BATH, "Bath is not better than Carlisle.", False),
        # The option described is not the one after "than", and without a "than" it is
        # the last one named before the comparative.
        (BATH, "The 4G coverage is better than in Carlisle.", True),
        (BATH, "Carlisle has 94% and Bath 97%, so Bath is better.", True),
        (CHEAPER, "Mobile Plus is worse value than Mobile Flex.", True),
        (UNLIMITED, "Mobile Unlimited has more data than Mobile Core.", True),
        (UNLIMITED, "Mobile Core has more data than Mobile Unlimited.", False),
    ],
)
def test_a_compare_answer_is_read_for_the_option_it_puts_ahead(asked, reply, expected):
    assert matches(asked, reply) is expected


@pytest.mark.parametrize(
    ("actor", "reply", "expected"),
    [
        ("a support agent", "A support agent makes the change once you have confirmed it.", True),
        ("the system, automatically", "Added automatically by the system, not by an agent.", True),
        (
            "the system, automatically",
            "It is stopped automatically. Not done by you or our team.",
            True,
        ),
        (
            "a support agent",
            "It is carried out by a support agent. It does not happen by itself.",
            True,
        ),
        ("the customer", "You do not need to register. The system already knows.", False),
        ("a support agent", "You need to arrange the repair. The test is run by an agent.", False),
        ("the customer", "It is set automatically by the system.", False),
        ("the customer", "Wifi calling is switched on in the phone's settings.", False),
        (
            "the system, automatically",
            "It is not a support agent who does this. It happens automatically.",
            True,
        ),
        ("the customer", "Yes, you will need to give a switching code from your network.", True),
        ("the customer", "It is your responsibility to check the number.", True),
        ("the customer", "An agent cannot make this change; you need to do it in the app.", True),
        # Known misreads, pinned: the customer told to ask is read as the customer doing
        # it, and a colon does not end the reach of "not".
        ("a support agent", "You will need to contact us, and we will make the change.", False),
        ("a support agent", "This is not your responsibility: an agent does it.", False),
        (
            "a support agent",
            "An agent cannot make this change; you need to do it in the app.",
            False,
        ),
    ],
)
def test_who_does_it_is_the_first_actor_the_reply_does_not_rule_out(actor, reply, expected):
    assert matches(question(answer=actor, answer_text=actor), reply) is expected


def test_a_sentence_in_the_key_may_lack_one_word_in_eight():
    step = "Check that the line is active and has not reached its spend cap."
    asked = question(type="procedure", answer=step, answer_text=step)
    reply = "The first thing to try is checking that the line is active and has not reached "
    assert matches(asked, reply + "its spend cap.") is True
    assert matches(asked, reply + "a limit.") is False
    # Two words of the twelve are one too many: here "its" and "spend", and nothing else.
    whole = "Check that the line is active and has not reached its spend cap."
    assert matches(asked, whole.replace("its spend cap", "the cap")) is False
    assert matches(asked, whole.replace("spend cap", "cap")) is True
    # The one word may not be a number or a word that turns the meaning round.
    assert matches(asked, whole.replace("has not", "has")) is False
    wait = "Wait 10 minutes and then restart the router by holding the button down."
    timed = question(type="procedure", answer=wait, answer_text=wait)
    assert matches(timed, wait.replace("the router", "it")) is True
    assert matches(timed, wait.replace("10 minutes", "a few minutes")) is False
    # A short key has to be there whole.
    assert matches(question(answer="full fibre", answer_text="full fibre"), "It is fibre.") is False


def test_the_action_is_scored_before_the_answer():
    assert score(question(), "decline", "I do not have that.")["correct"] is False
    assert score(question(expected="decline", answer=None), "decline", "")["correct"] is True
    assert score(question(expected="decline", answer=None), "answer", "£5")["correct"] is False
    handed = score(
        question(expected="hand_off", answer="billing team"),
        "hand_off",
        "I am passing you to our billing team.",
    )
    assert handed["correct"] is True
    assert handed["names_the_team"] is True


def test_a_list_answer_is_left_unscored_whatever_the_model_did():
    listed = question(answer=["mobile-plus", "mobile-unlimited"], answer_text="Mobile Plus")
    for action in ("answer", "decline", "hand_off"):
        scored = score(listed, action, "Mobile Plus and Mobile Unlimited.")
        assert scored["correct"] is None
        assert scored["right_action"] is (action == "answer")


def test_one_question_end_to_end_keeps_the_trace(kb_dir, index):
    seen: list[dict] = []
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=says(reply, seen))
    row = baseline.answer(client, index, question())
    assert row["correct"] is True
    assert row["failure"] is None
    assert len(row["retrieved"]) == baseline.TOP_K
    assert row["prompt_tokens"] == 900
    sent = seen[0]["messages"]
    # The fixed instruction is first and the question is last, for the prefix cache.
    assert sent[0]["content"] == baseline.SYSTEM
    assert sent[1]["content"].endswith("Customer's message: How much is Mobile Core a month?")
    assert "tools" not in seen[0]


def test_a_reply_that_is_not_the_asked_for_json_is_a_failure_not_a_crash(index):
    client = OllamaClient("subject", num_ctx=8192, transport=says("Sure! It is £16."))
    row = baseline.answer(client, index, question())
    assert row["failure"] == "unreadable_reply"
    assert row["correct"] is False


def test_retrieval_is_scored_against_the_manifest_by_path(kb_dir, index):
    records = [
        json.loads(line) | {}
        for line in (kb_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    relevance = DocumentIndex([r | {"doc_id": r["path"]} for r in records])
    stated = next(s for r in records for s in r["states"] if r["status"] == "current")
    need = {"atom": stated["atom"], "value": stated["value"], "item": None, "announced": False}
    holder = next(r["path"] for r in records if stated in r["states"] and stated["part"] is None)
    asked = question(needs=[need])
    assert baseline.retrieval_measures(asked, [holder], relevance)["all_needs_retrieved"] is True
    assert baseline.retrieval_measures(asked, [], relevance)["all_needs_retrieved"] is False


def test_the_summary_separates_retrieval_from_answering():
    def row(correct, retrieved, expected="answer"):
        return {
            "type": "lookup",
            "wording": "template",
            "expected": expected,
            "correct": correct,
            "right_action": True,
            "failure": None,
            "all_needs_retrieved": retrieved,
        }

    result = baseline.summarise(
        [row(True, True), row(False, True), row(False, False), row(None, True)]
    )["all"]
    assert result["questions"] == 4
    assert result["correct"] == round(1 / 3, 4)
    assert result["not_scored_by_rule"] == 1
    assert result["all_needs_retrieved"] == 0.75
    assert result["correct_when_all_needs_retrieved"] == 0.5
    assert result["correct_when_not"] == 0.0
    assert result["p95_first_token_s"] is None
    timed = [row(True, True) | {"first_token_s": second} for second in range(1, 101)]
    slow = baseline.summarise(timed)["all"]
    assert slow["median_first_token_s"] == 50.5
    assert slow["p95_first_token_s"] == 95.05


def test_a_hand_off_on_a_question_to_decline_is_its_own_count():
    def row(expected, action, correct):
        return {
            "type": "lookup",
            "wording": "template",
            "expected": expected,
            "action": action,
            "correct": correct,
            "right_action": expected == action,
            "failure": None,
        }

    rows = [
        row("answer", "answer", True),
        row("answer", "hand_off", False),
        row("decline", "decline", True),
        row("decline", "hand_off", False),
        row("decline", "hand_off", False),
        row("decline", "answer", False),
        row("decline", "none", False),
    ]
    result = baseline.summarise(rows)["all"]
    assert result["decline_questions"] == {
        "of": 5,
        "declined": 1,
        "handed_off": 2,
        "answered": 1,
        "neither": 1,
    }
    # The deciding score keeps the hand-offs wrong, so every question stays in it.
    assert result["correct"] == round(2 / 7, 4)
    # Counted right, only the hand-offs on questions to decline move: the hand-off on a
    # question the documents answer is still wrong.
    assert result["correct_if_a_hand_off_on_a_decline_counts"] == round(4 / 7, 4)
    assert baseline.summarise(rows[:2])["all"]["decline_questions"]["of"] == 0
    # What the target on wrong answers is read by: a question with an answer, answered,
    # and wrong. The hand-off above is not one, nor is the decline question answered.
    assert result["answered_and_wrong"] == {"count": 0, "of": 2, "share": 0.0, "answered": 1}
    more = [
        row("answer", "answer", False),
        row("answer", "answer", False),
        row("answer", "decline", False),
        # A list answer is not scored, so it is in neither the count nor what it is out of.
        row("answer", "answer", None),
        row("hand_off", "answer", False),
    ]
    wrong = baseline.summarise(rows + more)["all"]["answered_and_wrong"]
    assert wrong == {"count": 2, "of": 5, "share": 0.4, "answered": 3}
    third = baseline.summarise(rows[:2] + more[:1])["all"]["answered_and_wrong"]
    assert third == {"count": 1, "of": 3, "share": 0.3333, "answered": 2}
    none = baseline.summarise(rows[2:])["all"]["answered_and_wrong"]
    assert none == {"count": 0, "of": 0, "share": None, "answered": 0}


def test_the_run_record_holds_what_every_request_carries():
    client = OllamaClient("subject", num_ctx=8192, transport=says("{}"))
    sent = baseline.sent_with(asked(), client)
    assert (sent["temperature"], sent["thinking"], sent["max_reply_tokens"]) == (0.0, False, 300)
    strict = baseline.sent_with(asked(prompt="strict-hand-off"), client)
    # The prompt's text is recorded, so an edit under the same name shows.
    assert strict["system_prompt_sha256"] != sent["system_prompt_sha256"]
    assert strict["reply_schema_sha256"] == sent["reply_schema_sha256"]


def test_a_request_asks_for_thinking_as_the_record_says(index):
    seen: list[dict] = []
    reply = json.dumps({"action": "answer", "answer": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=says(reply, seen))
    baseline.answer(client, index, question(), baseline.PROMPTS["baseline"])
    assert seen[0]["think"] is False
    assert seen[0]["options"]["num_predict"] == baseline.MAX_REPLY_TOKENS == 300


def thinks(thinking: str, text: str, seen: list[dict], reason: str = "stop") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        seen.append(sent)
        # As measured: where the reply comes, the thinking is counted with the prompt and
        # the reply alone as output; where the thinking is cut off at the limit, the
        # prompt is counted alone and the output is the limit.
        counted = (
            {"prompt_eval_count": 900, "eval_count": sent["options"]["num_predict"]}
            if reason == "length"
            else {"prompt_eval_count": 1100, "eval_count": 20}
        )
        chunks = [
            {"message": {"role": "assistant", "content": "", "thinking": thinking}, "done": False},
            {"message": {"role": "assistant", "content": text}, "done": False},
            {"message": {"content": ""}, "done": True, "done_reason": reason} | counted,
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


def test_a_run_that_thinks_is_given_room_for_it_and_keeps_what_it_thought(index):
    seen: list[dict] = []
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=thinks("Core is £16.", reply, seen))
    row = baseline.answer(client, index, question(), think=True)
    assert seen[0]["think"] is True
    # The limit covers the thinking, so it is the reply's own and the thinking's together.
    assert seen[0]["options"]["num_predict"] == 300 + baseline.THINKING_TOKENS
    assert baseline.reply_limit(True) == 300 + baseline.THINKING_TOKENS
    assert baseline.reply_limit(False) == 300
    assert row["thinking"] == "Core is £16." and row["correct"] is True
    assert row["first_token_s"] <= row["first_reply_token_s"]
    # The thinking is not read as the reply.
    assert "Core is £16." not in row["raw"] and row["reply"] == "It is £16 a month."
    # A run that does not think keeps neither, so its rows are as they always were.
    client = OllamaClient("subject", num_ctx=8192, transport=says(reply))
    plain = baseline.answer(client, index, question())
    assert "thinking" not in plain and "first_reply_token_s" not in plain
    # Thinking that ran into the limit left no reply: a failure, and counted wrong.
    client = OllamaClient(
        "subject", num_ctx=8192, transport=thinks("Core is", "", [], reason="length")
    )
    cut = baseline.answer(client, index, question(), think=True)
    assert (cut["failure"], cut["correct"], cut["done_reason"]) == (
        "unreadable_reply",
        False,
        "length",
    )
    assert cut["first_reply_token_s"] is None and cut["thinking"] == "Core is"
    assert (cut["prompt_tokens"], cut["output_tokens"]) == (900, 300 + baseline.THINKING_TOKENS)


def test_thinking_changes_nothing_else_that_the_model_is_sent(index):
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    sent: dict[bool, dict] = {}
    for think in (False, True):
        seen: list[dict] = []
        client = OllamaClient("subject", num_ctx=8192, transport=thinks("Hm.", reply, seen))
        baseline.answer(client, index, question(), baseline.PROMPTS["strict-hand-off"], 3, think)
        (sent[think],) = seen
    off, on = sent[False], sent[True]
    assert (off["think"], on["think"]) == (False, True)
    assert (off["options"]["num_predict"], on["options"]["num_predict"]) == (300, 2348)
    # The instruction, the documents, the question, the schema, the seed and every other
    # setting are the same in both.
    assert off | {"think": True, "options": on["options"]} == on
    assert off["options"] | {"num_predict": 2348} == on["options"]
    assert off["format"] == baseline.SCHEMA and off["options"]["seed"] == 0
    assert off["messages"][0]["content"] == baseline.PROMPTS["strict-hand-off"]
    assert off["messages"][1]["content"].count("[Document ") == 3


def test_a_run_sends_what_its_record_says_about_thinking(kb_dir, tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(question(subsets=["smoke"], key="k", traps=[])) + "\n")
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    monkeypatch.setattr(baseline.provenance, "model_digests", lambda names, url: {"subject": "d"})
    monkeypatch.setattr(baseline.provenance, "environment", lambda url, models: {"python": "3"})
    monkeypatch.setattr(baseline.provenance, "commit", lambda: "abc")
    for thinking in (True, False):
        seen: list[dict] = []
        client = OllamaClient("subject", num_ctx=8192, transport=thinks("Hm.", reply, seen))
        monkeypatch.setattr(baseline, "OllamaClient", lambda *a, client=client, **k: client)
        out = tmp_path / f"run-{thinking}"
        args = asked(questions=questions, out=out, kb=kb_dir, thinking=thinking)
        summary = baseline.run(args)
        recorded = json.loads((out / "run.json").read_text())["settings"]
        # The request carries what the record says, read from the request itself.
        assert recorded["thinking"] is seen[0]["think"] is thinking
        assert recorded["max_reply_tokens"] == seen[0]["options"]["num_predict"]
        assert recorded["max_reply_tokens"] == (2348 if thinking else 300)
        assert summary["thinking"] is thinking
        row = json.loads((out / "results.jsonl").read_text())
        assert ("thinking" in row) is thinking and ("first_reply_token_s" in row) is thinking


def test_the_summary_times_the_reply_of_a_run_that_thinks_and_counts_what_was_cut_off():
    def row(**more):
        return {
            "type": "lookup", "wording": "template", "expected": "answer", "correct": True,
            "right_action": True, "failure": None, "first_token_s": 1.0, "done_reason": "stop",
        } | more  # fmt: skip

    plain = baseline.summarise([row(), row(done_reason="length")])["all"]
    assert plain["stopped_at_the_output_limit"] == 1
    assert "median_first_reply_token_s" not in plain and "p95_first_reply_token_s" not in plain
    thought = [row(first_reply_token_s=float(second)) for second in range(1, 101)]
    thought.append(row(first_reply_token_s=None, done_reason="length", failure="unreadable_reply"))
    result = baseline.summarise(thought)["all"]
    # The first token is the thinking's; the reply's is kept beside it. The row with no
    # reply has no time for one and is in the count of those cut off.
    assert (result["median_first_token_s"], result["median_first_reply_token_s"]) == (1.0, 50.5)
    assert result["p95_first_reply_token_s"] == 95.05
    assert (result["stopped_at_the_output_limit"], result["failures"]) == (1, 1)
    # With the rows stopped at the limit counted right: the most a higher limit could
    # give. A row that ended by itself keeps its score, and an unscored row stays unscored.
    # A failure that was not at the limit (the prompt did not fit) stays wrong too.
    cut = row(correct=False, done_reason="length", failure="unreadable_reply")
    no_fit = {k: v for k, v in row(correct=False, failure="context_overflow").items()}
    del no_fit["done_reason"]
    # A row stopped at the limit is counted right whether or not its reply could be read.
    rows = [row(), row(correct=False), cut, cut | {"failure": None}, no_fit]
    rows.append(row(correct=None, done_reason="length"))
    lifted = baseline.summarise(rows)["all"]
    assert lifted["correct"] == round(1 / 5, 4)
    assert lifted["correct_if_stopped_at_the_output_limit_counts"] == round(3 / 5, 4)
    assert (lifted["stopped_at_the_output_limit"], lifted["failures"]) == (3, 2)
    assert plain["correct_if_stopped_at_the_output_limit_counts"] == plain["correct"] == 1.0


def test_the_summary_counts_the_replies_longer_than_a_run_that_does_not_think_may_write():
    def row(tokens, raw='{"action": "answer", "reply": "It is £16."}', **more):
        return {
            "type": "lookup", "wording": "template", "expected": "answer", "correct": True,
            "right_action": True, "failure": None, "done_reason": "stop", "raw": raw,
            "output_tokens": tokens,
        } | more  # fmt: skip

    limit = baseline.MAX_REPLY_TOKENS
    assert limit == 300
    # A run that does not think: a reply cut off at the limit is as long as one can be,
    # and is not over it. It is still a reply, though it could not be read.
    cut = row(limit, raw='{"action": "answer", "reply": "It', done_reason="length", correct=False)
    no_fit = {"type": "lookup", "wording": "template", "expected": "answer", "correct": False}
    no_fit |= {"right_action": False, "failure": "context_overflow"}
    plain = baseline.summarise([row(20), row(127), cut, no_fit])["all"]
    assert plain["long_replies"] == {
        "count": 0,
        "of": 3,
        "over_tokens": limit,
        "longest_tokens": limit,
    }
    # A run that thinks. A row whose thinking ran into the limit has no reply: what it
    # wrote is thinking, and is not counted as a reply however long it is.
    most = baseline.reply_limit(True)
    thought_only = row(most, raw="", done_reason="length", correct=False, thinking="…")
    thought_only |= {"failure": "unreadable_reply", "first_reply_token_s": None}
    rows = [row(20, thinking="…"), row(limit, thinking="…"), row(limit + 1, thinking="…")]
    # A reply that ran to the higher limit is counted too, though it could not be read.
    rows += [row(most, raw='{"action": "ans', done_reason="length", correct=False, thinking="…")]
    result = baseline.summarise([*rows, thought_only])["all"]
    assert result["long_replies"] == {
        "count": 2,
        "of": 4,
        "over_tokens": limit,
        "longest_tokens": most,
    }
    assert result["stopped_at_the_output_limit"] == 2
    # Each group of the summary has its own count.
    wide = baseline.summarise([*rows, row(900, type="compute")])
    assert wide["type:compute"]["long_replies"]["count"] == 1
    assert wide["type:lookup"]["long_replies"]["count"] == 2
    # No reply at all leaves nothing to count, and no longest.
    assert baseline.summarise([thought_only, no_fit])["all"]["long_replies"] == {
        "count": 0,
        "of": 0,
        "over_tokens": limit,
        "longest_tokens": None,
    }


def test_the_run_record_says_whether_the_run_thought():
    client = OllamaClient("subject", num_ctx=8192, transport=says("{}"))
    on, off = asked(thinking=True), asked()
    sent = baseline.sent_with(on, client)
    assert (sent["thinking"], sent["max_reply_tokens"]) == (True, 300 + baseline.THINKING_TOKENS)
    assert baseline.settings(on)["thinking"] is True and baseline.settings(off)["thinking"] is False
    # Nothing else that is recorded differs, the instruction included.
    differs = {k for k, v in sent.items() if baseline.sent_with(off, client)[k] != v}
    assert differs == {"thinking", "max_reply_tokens"}


def test_runs_made_from_different_question_files_are_not_compared_as_they_stand(tmp_path):
    module = script("compare_runs")
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old.write_text(json.dumps(question(answer=70, answer_text="70")) + "\n")
    new.write_text(json.dumps(question(answer=70, answer_text="70p")) + "\n")
    records = {
        "a": {"inputs": {"questions": baseline.provenance.file_hash(old)}, "commits": ["abc"]},
        "b": {"inputs": {"questions": baseline.provenance.file_hash(new)}, "commits": ["abc"]},
    }
    with pytest.raises(SystemExit, match="different question files"):
        module.answer_keys(records, new, one_key=False)
    said = module.answer_keys(records, new, one_key=True)
    assert said["question_files_differ"] is True
    assert said["scored_with"] == baseline.provenance.file_hash(new)
    assert said["scored_at_commit"] == baseline.provenance.commit()
    same = module.answer_keys({"a": records["b"], "b": records["b"]}, new, one_key=False)
    assert (same["question_files_differ"], same["scored_with"]) == (False, module.OWN_SCORES)
    assert same["scored_at_commit"] == "abc"
    # Nor are two runs whose scores are from different commits, or not from a clean one:
    # the scoring rule may have changed between them.
    made = records["b"]
    for a, b in (
        ({"rescored_at": ["abc", "def"]}, {}),
        ({"commits": ["abc", "def"]}, {"commits": ["abc", "def"]}),
        ({"commits": ["abc-changed"]}, {"commits": ["abc-changed"]}),
        ({"commits": [None]}, {"commits": [None]}),
        ({"commits": []}, {"commits": []}),
    ):
        with pytest.raises(SystemExit, match="scores are not from one commit"):
            module.answer_keys({"a": made | a, "b": made | b}, new, one_key=False)
        assert module.answer_keys({"a": made | a, "b": made | b}, new, one_key=True)
    # A run made at another commit and scored again at this one is scored by the one rule.
    again = {"a": made | {"commits": ["old"], "rescored_at": ["zzz", "abc"]}, "b": made}
    assert module.answer_keys(again, new, one_key=False)["scored_at_commit"] == "abc"
    # A run with no record cannot be checked, so it is not compared as it stands either.
    with pytest.raises(SystemExit, match="no record of the question file"):
        module.answer_keys({"a": None, "b": records["b"]}, new, one_key=False)
    unknown = module.answer_keys({"a": None, "b": records["b"]}, new, one_key=True)
    assert unknown["question_files_differ"] == "not known"
    # The same reply, wrong by the old key and right by the new one, is scored by one file.
    saved = {"q-1": {"id": "q-1", "action": "answer", "reply": "It costs 70p a minute.",
                     "correct": False}}  # fmt: skip
    assert module.scored_by(saved, new)["q-1"]["correct"] is True
    assert module.scored_by(saved, new)["q-1"]["reply"] == "It costs 70p a minute."
    # A row the file does not hold is not dropped without a word.
    with pytest.raises(SystemExit, match="1 of the run's 2 questions are not in"):
        module.scored_by(saved | {"q-9": saved["q-1"]}, new)


def test_one_key_scores_both_runs_before_they_are_compared(tmp_path, monkeypatch, capsys):
    module = script("compare_runs")
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    # Three questions on two keys.
    asked = [
        question(id=f"q-{n}", answer=70, answer_text="70", key=f"k{min(n, 2)}") for n in (1, 2, 3)
    ]
    old.write_text("".join(json.dumps(q) + "\n" for q in asked))
    new.write_text("".join(json.dumps(q | {"answer_text": "70p"}) + "\n" for q in asked))
    for name, file, said in (("before", old, "£0.70 a minute"), ("after", new, "70p a minute")):
        folder = tmp_path / name
        folder.mkdir()
        made = {"inputs": {"questions": baseline.provenance.file_hash(file)}}
        (folder / "run.json").write_text(json.dumps(made))
        rows = [
            {"id": q["id"], "expected": "answer", "action": "answer", "reply": said}
            | {"correct": name == "after"}
            for q in asked
        ]
        (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    command = ["compare_runs.py", str(tmp_path / "before"), str(tmp_path / "after")]
    monkeypatch.setattr(sys, "argv", [*command, "--questions", str(new)])
    with pytest.raises(SystemExit, match="different question files"):
        module.main()
    monkeypatch.setattr(sys, "argv", [*command, "--questions", str(new), "--one-key"])
    module.main()
    result = json.loads(capsys.readouterr().out)
    # By their own scores the runs differ on both questions. By one key they agree: the
    # reply was right before as well, and only the key had changed.
    assert (result["correct_a"], result["correct_b"]) == (1.0, 1.0)
    assert result["right_in_b_only"] == 0
    assert result["answer_keys"]["scored_with"] == baseline.provenance.file_hash(new)
    # The comparison within each kind of question is written too, grouped by key as the
    # whole is, with the smallest p-value the grouped test can give.
    assert result["smallest_grouped_p"] == module.SMALLEST_P
    assert list(result["by_what_was_expected"]) == ["answer"]
    within = result["by_what_was_expected"]["answer"]
    assert (within["questions"], within["groups_resampled"]) == (3, 2)
    assert (result["questions"], result["groups_resampled"]) == (3, 2)
    # With a hand-off on a question to decline counted right as well, the second
    # comparison is worked out from the rows as scored by the one key, not as saved.
    monkeypatch.setattr(
        sys,
        "argv",
        [*command, "--questions", str(new), "--one-key", "--hand-off-on-a-decline-counts"],
    )
    module.main()
    both = json.loads(capsys.readouterr().out)
    second = both.pop("if_a_hand_off_on_a_decline_counts")
    assert both == result
    assert (second["correct_a"], second["correct_b"]) == (1.0, 1.0)
    assert (second["right_in_a_only"], second["right_in_b_only"]) == (0, 0)


def test_a_comparison_is_given_again_with_a_hand_off_on_a_decline_counted_right(
    tmp_path, monkeypatch, capsys
):
    module = script("compare_runs")
    # Six questions to answer on three keys and six to decline on three.
    kinds = [("answer", f"k{n // 2}") for n in range(6)] + [
        ("decline", f"d{n // 2}") for n in range(6)
    ]
    asked = [
        {"id": f"q-{n:02}", "key": key, "split": "development", "expected": expected}
        for n, (expected, key) in enumerate(kinds)
    ]
    questions = tmp_path / "questions.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q in asked))
    # What each run did with each question. The second run turns three hand-offs on
    # questions to decline into declines, and one decline into a hand-off. It also
    # answers a question the first handed off, which is a gain however hand-offs on
    # questions to decline are counted, and gets one answer wrong that the first got right.
    did = {
        "before": ["answer", "hand_off", "answer", "answer", "wrong", "decline"]
        + ["hand_off", "hand_off", "decline", "decline", "hand_off", "decline"],
        "after": ["answer", "answer", "answer", "wrong", "wrong", "decline"]
        + ["decline", "decline", "decline", "hand_off", "decline", "decline"],
    }
    made = {"inputs": {"questions": baseline.provenance.file_hash(questions)}, "commits": ["abc"]}
    rows = {}
    for name, actions in did.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps(made))
        rows[name] = [
            {
                "id": q["id"], "type": "lookup", "wording": "template", "failure": None,
                "expected": q["expected"], "action": "answer" if action == "wrong" else action,
                "right_action": action == q["expected"], "correct": action == q["expected"],
                "reply": "",
            }
            for q, action in zip(asked, actions, strict=True)
        ]  # fmt: skip
        (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[name]))
    command = ["compare_runs.py", str(tmp_path / "before"), str(tmp_path / "after")]
    command += ["--questions", str(questions)]
    monkeypatch.setattr(sys, "argv", command)
    module.main()
    plain_text = capsys.readouterr().out
    plain = json.loads(plain_text)
    assert "if_a_hand_off_on_a_decline_counts" not in plain
    assert (plain["right_in_a_only"], plain["right_in_b_only"]) == (2, 4)
    out = tmp_path / "compared.json"
    monkeypatch.setattr(
        sys, "argv", [*command, "--hand-off-on-a-decline-counts", "--out", str(out)]
    )
    module.main()
    text = capsys.readouterr().out
    assert out.read_text() == text
    result = json.loads(text)
    # The option adds its block at the end and changes nothing before it.
    second = result.pop("if_a_hand_off_on_a_decline_counts")
    assert list(result) == list(plain) and result == plain
    assert text.startswith(plain_text[: plain_text.rindex("}")].rstrip() + ",\n")
    assert "decided on is the main comparison's" in second["read_with"]
    assert second["hand_offs_on_a_question_to_decline"] == {"a": 3, "b": 1}
    # Every hand-off on a question to decline is right now, in both runs, so the four
    # questions to decline no longer differ. The hand-off on a question to answer is
    # still wrong, so its gain stays, and so does the answer lost.
    assert (second["right_in_a_only"], second["right_in_b_only"]) == (1, 1)
    assert (second["questions"], second["groups_resampled"]) == (12, 6)
    assert (second["difference_b_minus_a"], second["discordant_share"]) == (0.0, round(2 / 12, 4))
    assert second["grouped_sign_flip_p"] == 1.0 and second["mcnemar_exact_p"] == 1.0
    low, high = second["difference_95_interval"]
    assert low < 0.0 < high
    assert second["smallest_grouped_p"] == module.SMALLEST_P
    # Each run's score in it is the one its own summary gives under the same name.
    for side, name in (("a", "before"), ("b", "after")):
        summary = baseline.summarise(rows[name])["all"]
        assert second[f"correct_{side}"] == summary["correct_if_a_hand_off_on_a_decline_counts"]
        assert plain[f"correct_{side}"] == summary["correct"]

    # The same statistics as the first comparison, worked out the same way: it is the
    # comparison of the two runs with those rows marked right and nothing else changed.
    def counted_right(row: dict) -> dict:
        handed_off = (row["expected"], row["action"]) == ("decline", "hand_off")
        return row | {"correct": row["correct"] or handed_off}

    marked = [{r["id"]: counted_right(r) for r in rows[name]} for name in ("before", "after")]
    keys = module.question_keys(questions)
    again = module.compare(*marked, keys)
    assert {name: second[name] for name in again} == again
    assert second["by_what_was_expected"] == module.by_what_was_expected(*marked, keys)
    assert list(second) == [
        "read_with", "hand_offs_on_a_question_to_decline", *again,
        "smallest_grouped_p", "by_what_was_expected",
    ]  # fmt: skip
    # Within the questions to decline nothing differs any more; within those to answer
    # the comparison is the first one's.
    declines = second["by_what_was_expected"]["decline"]
    assert (declines["correct_a"], declines["correct_b"]) == (1.0, 1.0)
    assert second["by_what_was_expected"]["answer"] == plain["by_what_was_expected"]["answer"]
    assert plain["by_what_was_expected"]["decline"]["right_in_b_only"] == 3
    # A question only one run holds is not among the hand-offs counted.
    a, b = marked[0], {i: r for i, r in marked[1].items() if i != "q-06"}
    fewer = module.with_hand_offs_counted(a, b, keys)
    assert fewer["hand_offs_on_a_question_to_decline"] == {"a": 2, "b": 1}
    assert fewer["questions"] == 11


def test_a_run_writes_what_every_request_carried_into_its_record(kb_dir, tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(question(subsets=["smoke"], key="k", traps=[])) + "\n")
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=says(reply))
    monkeypatch.setattr(baseline, "OllamaClient", lambda *a, **k: client)
    monkeypatch.setattr(baseline.provenance, "model_digests", lambda names, url: {"subject": "d"})
    monkeypatch.setattr(baseline.provenance, "environment", lambda url, models: {"python": "3"})
    monkeypatch.setattr(baseline.provenance, "commit", lambda: "abc")
    out = tmp_path / "run"
    args = asked(questions=questions, out=out, kb=kb_dir)
    baseline.run(args)
    settings = json.loads((out / "run.json").read_text())["settings"]
    assert settings == settings | baseline.sent_with(args, client) | {"seed": 0}
    assert settings["thinking"] is False and settings["max_reply_tokens"] == 300
    # A record made before these were kept does not match, and the message says why
    # and where to resume from.
    earlier = {k: v for k, v in settings.items() if k not in baseline.sent_with(args, client)}
    made = json.loads((out / "run.json").read_text()) | {"settings": earlier, "commits": ["old"]}
    (out / "run.json").write_text(json.dumps(made))
    with pytest.raises(SystemExit, match=r"a record without these.*started at \(old\)"):
        baseline.run(args)
    # The first commit is the one named, whatever the run was resumed at afterwards.
    (out / "run.json").write_text(json.dumps(made | {"commits": ["old", "later-changed"]}))
    with pytest.raises(SystemExit, match=r"started at \(old\)"):
        baseline.run(args)
    # A run is not resumed with thinking switched on: its earlier rows did not think.
    args.thinking = True
    (out / "run.json").write_text(json.dumps(made | {"settings": settings}))
    with pytest.raises(
        SystemExit, match=r"different: settings\.max_reply_tokens, settings\.thinking\. "
    ):
        baseline.run(args)
    args.thinking = False
    # A setting that really changed still gets the plain message.
    args.top_k = 3
    (out / "run.json").write_text(json.dumps(made | {"settings": settings}))
    with pytest.raises(SystemExit, match="started with something different: settings.top_k"):
        baseline.run(args)


def test_the_report_row_has_a_cell_for_each_heading_and_shows_the_decline_counts():
    report = script("build_report")
    every = {
        "questions": 300, "correct": 0.7292, "right_action": 0.82, "all_needs_retrieved": 0.8,
        "correct_when_all_needs_retrieved": 0.85, "median_first_token_s": 2.7,
        "p95_first_token_s": 4.3, "failures": 0,
        "correct_if_a_hand_off_on_a_decline_counts": 0.7396,
        "decline_questions": {"of": 27, "declined": 24, "handed_off": 2, "answered": 0,
                              "neither": 1},
    }  # fmt: skip
    text = report.answering({"new": {"all": every}})
    cells = [line.count("|") for line in text.splitlines() if line.startswith("|")]
    assert len(set(cells)) == 1
    assert "| 24, 2, 0 of 27, and 1 with no reply to read |" in text
    assert "| 72.9% | 74.0% | 82.0% | n/a | 24, 2, 0 of 27" in text
    # A summary made before the counts were kept shows that it has none, and one made
    # before the search was timed has no wait with the search in it. Neither has the
    # count of rows stopped at the output limit, nor the score with them counted right.
    old = {k: v for k, v in every.items() if "decline" not in k}
    # Nor has it the count of wrong answers given, nor the count of long replies.
    assert text.count("n/a") == 5 and report.answering({"old": {"all": old}}).count("n/a") == 7
    timed = every | {"p95_search_and_first_token_s": 5.1, "stopped_at_the_output_limit": 7}
    wrong = {"count": 1382, "of": 3096, "share": 0.4464, "answered": 2586}
    timed |= {"answered_and_wrong": wrong}
    timed |= {"correct_if_stopped_at_the_output_limit_counts": 0.7526}
    # A summary made before the long replies were counted shows that it has no count.
    before = report.answering({"reranked": {"all": timed}})
    assert "| 7 | 75.3% | n/a | 0 |" in before and before.count("n/a") == 1
    short = {"count": 0, "of": 3499, "over_tokens": 300, "longest_tokens": 127}
    timed |= {"long_replies": short}
    with_search = report.answering({"reranked": {"all": timed}})
    # Where the model does not think, the first token is the reply's, and no reply is
    # longer than the limit: a count of none, not a figure that is missing.
    assert (
        "| 2.7 s | 4.3 s | 5.1 s | 4.3 s | 7 | 75.3% "
        "| 0 of 3,499 over 300 tokens; the longest 127 | 0 |"
    ) in with_search
    assert with_search.count("n/a") == 0
    assert "| 82.0% | 1,382 of 3,096 (44.6%); 2,586 answered | 24, 2, 0 of 27" in with_search
    assert "it is read with the number answered" in with_search
    # No wrong answer is a count of none, not a figure that is missing.
    no_wrong = timed | {"answered_and_wrong": wrong | {"count": 0, "share": 0.0}}
    assert "| 0 of 3,096 (0.0%); 2,586 answered |" in report.answering({"r": {"all": no_wrong}})
    assert "| Right action | Answered and wrong, of the answerable questions scored |" in (
        with_search
    )
    nothing = {"count": 0, "of": 0, "share": None, "answered": 0}
    no_answerable = timed | {"answered_and_wrong": nothing}
    assert "| 82.0% | n/a | 24, 2, 0" in report.answering({"run": {"all": no_answerable}})
    # No row stopped at the limit is a count of none, not a figure that is missing.
    none_cut = timed | {"stopped_at_the_output_limit": 0}
    assert "| 4.3 s | 0 | 75.3% | 0 of 3,499 " in report.answering({"run": {"all": none_cut}})
    heading = next(line for line in with_search.splitlines() if line.startswith("| Run |"))
    assert heading.endswith(
        "| Search and first token, 95th percentile | First token of the reply, 95th percentile "
        "| Stopped at the output limit | Correct, with those counted right "
        "| Replies longer than a run that does not think may write | Failures |"
    )
    assert "bounds each run's own score" in with_search
    assert "differs from the others in the room its reply had" in with_search
    # Where it thinks, the reply's first token is its own figure, over the rows that replied,
    # and its replies may be longer than another run's: how many were, and the longest.
    long = {"count": 12, "of": 3478, "over_tokens": 300, "longest_tokens": 1204}
    thought = {
        "all": timed | {"p95_first_reply_token_s": 31.2, "long_replies": long},
        "thinking": True,
    }
    assert (
        "| 2.7 s | 4.3 s | 5.1 s | 31.2 s | 7 | 75.3% "
        "| 12 of 3,478 over 300 tokens; the longest 1,204 | 0 |"
    ) in report.answering({"t": thought})
    unthought = {"all": timed, "thinking": True}
    assert "| 5.1 s | n/a | 7 |" in report.answering({"t": unthought})
    # A run in which no reply came has nothing to count them of.
    no_reply = {"count": 0, "of": 0, "over_tokens": 300, "longest_tokens": None}
    silent = report.answering({"run": {"all": timed | {"long_replies": no_reply}}})
    assert "| 7 | 75.3% | n/a | 0 |" in silent


def test_the_strict_prompt_differs_from_the_baseline_in_the_hand_off_rule_only(index):
    strict = baseline.PROMPTS["strict-hand-off"]
    assert baseline.PROMPTS["baseline"] == baseline.SYSTEM
    assert strict.replace(baseline.STRICT_HAND_OFF_RULE, baseline.HAND_OFF_RULE) == baseline.SYSTEM
    seen: list[dict] = []
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=says(reply, seen))
    baseline.answer(client, index, question(), strict)
    assert seen[0]["messages"][0]["content"] == strict


def test_two_runs_are_compared_on_their_discordant_pairs():
    import importlib.util

    path = Path(__file__).parent.parent / "scripts" / "compare_runs.py"
    spec = importlib.util.spec_from_file_location("compare_runs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(correct: list) -> dict:
        return {
            str(i): {"correct": c, "expected": "answer", "action": "answer"}
            for i, c in enumerate(correct)
        }

    # The last two questions are each unscored in one run, and are left out of both sides.
    a = run([True] * 10 + [False] * 10 + [None, True])
    b = run([True] * 8 + [False] * 2 + [True] * 9 + [False] + [True, None])
    result = module.compare(a, b, draws=2000)
    assert result["questions"] == 20
    assert result["discordant_share"] == 0.55
    assert result["groups_resampled"] == 20
    # Questions that share a key are resampled together.
    keys = {str(i): f"key-{i // 2}" for i in range(22)}
    grouped = module.compare(a, b, keys, draws=2000)
    assert grouped["groups_resampled"] == 10
    assert grouped["difference_b_minus_a"] == 0.35
    assert (result["right_in_a_only"], result["right_in_b_only"]) == (2, 9)
    assert result["difference_b_minus_a"] == 0.35
    assert result["difference_95_interval"][0] < 0.35 < result["difference_95_interval"][1]
    assert module.mcnemar_exact(2, 9) == pytest.approx(0.0654, abs=1e-4)
    assert module.mcnemar_exact(0, 0) == 1.0
    assert module.mcnemar_exact(5, 5) == 1.0


def embeds_by_words(seen: list[dict]) -> httpx.MockTransport:
    """A stand-in embedding model: one dimension per word of a small vocabulary."""
    vocabulary = ["unlimited", "roaming", "fibre", "refund", "warranty", "voicemail"]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        rows = [[text.lower().count(word) + 0.01 for word in vocabulary] for text in body["input"]]
        return httpx.Response(200, json={"embeddings": rows})

    return httpx.MockTransport(handler)


def test_dense_search_is_exact_cosine_and_its_cache_is_reused(index, tmp_path):
    seen: list[dict] = []
    embedder = Embedder(transport=embeds_by_words(seen))
    dense = DenseIndex(index, embedder, tmp_path)
    assert dense.matrix.shape == (len(index.paths), 6)
    assert np.allclose(np.linalg.norm(dense.matrix, axis=1), 1.0, atol=1e-5)
    assert seen[0]["truncate"] is False
    assert seen[0]["input"][0].startswith("search_document: ")
    calls = len(seen)
    hits = dense.search("voicemail", 5)
    assert seen[-1]["input"] == ["search_query: voicemail"]
    assert all("voicemail" in hit.text.lower() for hit in hits)
    assert hits[0].score >= hits[-1].score
    again = DenseIndex(index, embedder, tmp_path)
    assert len(seen) == calls + 1
    assert np.array_equal(again.matrix, dense.matrix)


def test_fusion_ranks_a_document_found_by_both_above_one_found_by_either(index, tmp_path):
    dense = DenseIndex(index, Embedder(transport=embeds_by_words([])), tmp_path)
    hybrid = HybridIndex(index, dense, depth=20)
    query = "How long are voicemail messages kept?"
    by_keyword = [hit.path for hit in index.search(query, 20)]
    by_dense = [hit.path for hit in dense.search(query, 20)]
    fused = hybrid.search(query, 5)
    assert len(fused) == 5
    in_both = set(by_keyword) & set(by_dense)
    assert in_both
    assert fused[0].path in in_both
    assert fused[0].score <= 2 / 61


def script(name: str):
    import importlib.util

    path = Path(__file__).parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_power_calculation_reproduces_known_figures():
    power = script("power_calculation")
    assert power.needed(0.20, 0.02) == 3923
    assert power.unpaired(0.80, 0.02) == 6039
    assert round(100 * power.detectable(0.20, 3500), 1) == 2.1
    assert 0.75 < power.exact_power(0.20, power.detectable(0.20, 3500), 3500) < 0.80
    # A stricter level needs a bigger change, and fewer real questions do too.
    assert power.detectable(0.20, 3500, 0.05 / 8) > power.detectable(0.20, 3500)
    assert power.detectable(0.20, 3500 / 2.5) > power.detectable(0.20, 3500)
    assert round(power.goal_met_below(3500, 0.02), 2) == 0.18


# Each run in a comparison was made at its own commit and scored again at one.
SCORED = {"models": {"m": "1"}, "inputs": {}, "settings": {}, "rescored_at": ["sss"]}


def comparison(change: str, p: float, difference: float, **other) -> dict:
    return {
        "runs": {"a": "baseline", "b": change},
        "covers": {"development_questions": 3500, "of": 3500, "other_questions": 0},
        "run_records": {
            "a": SCORED | {"commits": ["aaa"]},
            "b": SCORED | {"commits": ["bbb"]},
        },
        "questions": 3400,
        "grouped_sign_flip_p": p,
        "difference_b_minus_a": difference,
        "difference_95_interval": [difference - 0.02, difference + 0.02],
    } | other


def test_changes_are_decided_with_holm_on_the_grouped_test():
    decide = partial(script("decide_changes").decide, at="sss")
    decided = decide(
        [
            comparison("clear", 0.0001, 0.03),
            comparison("passes_alone_only", 0.02, 0.02),
            comparison("worse", 0.0001, -0.03),
        ],
        planned=8,
    )
    assert decided["clear"]["accepted"] is True
    assert decided["clear"]["scored_at_commit"] == "sss"
    assert decided["clear"]["holm_adjusted_p"] == pytest.approx(0.0008)
    assert decided["passes_alone_only"]["accepted"] is False
    assert decided["worse"]["accepted"] is False
    # Just over Holm's second level: 0.007145 * 7 is above 5%, and is not rounded under it.
    close = decide([comparison("x", 0.0001, 0.03), comparison("y", 0.007145, 0.03)], planned=8)
    assert close["y"]["accepted"] is False


def test_a_decision_stops_on_comparisons_the_rule_does_not_cover():
    decide = partial(script("decide_changes").decide, at="sss")
    smoke = {"development_questions": 300, "of": 3500, "other_questions": 0}
    mixed = {"development_questions": 3500, "of": 3500, "other_questions": 12}
    with pytest.raises(SystemExit, match="whole development set"):
        decide([comparison("a", 0.5, 0.0, covers=smoke)], planned=8)
    with pytest.raises(SystemExit, match="whole development set"):
        decide([comparison("a", 0.5, 0.0, covers=mixed)], planned=8)
    with pytest.raises(SystemExit, match="different baselines"):
        other = comparison("b", 0.5, 0.0, runs={"a": "another", "b": "b"})
        decide([comparison("a", 0.5, 0.0), other], planned=8)
    with pytest.raises(SystemExit, match="more than one comparison"):
        decide([comparison("a", 0.5, 0.0), comparison("a", 0.4, 0.0)], planned=8)
    base = comparison("a", 0.5, 0.0)["run_records"]["a"]
    with pytest.raises(SystemExit, match="models, inputs or settings differ"):
        changed = {"a": base | {"models": {"m": "2"}}, "b": base}
        decide([comparison("a", 0.5, 0.0), comparison("b", 0.5, 0.0, run_records=changed)], 8)
    # A baseline resumed between two comparisons has one more commit and is still the same.
    resumed = {"a": base | {"commits": ["aaa", "ccc"]}, "b": base}
    with pytest.raises(SystemExit, match="what produced it is not known"):
        decide([comparison("a", 0.5, 0.0, run_records={"a": {"models": {}}, "b": base})], 8)
    assert (
        len(decide([comparison("a", 0.5, 0.0), comparison("b", 0.5, 0.0, run_records=resumed)], 8))
        == 2
    )
    with pytest.raises(SystemExit, match="different question or wording files"):
        one = base | {"inputs": {"questions": "q", "wording": "w", "wording_2": "d", "kb": "k"}}
        other = base | {"inputs": {"questions": "q", "wording": "w", "kb": "k"}}
        decide([comparison("a", 0.5, 0.0, run_records={"a": one, "b": other})], planned=8)
    with pytest.raises(SystemExit, match="different question or wording files"):
        third = one | {"inputs": one["inputs"] | {"wording_3": "x"}}
        decide([comparison("a", 0.5, 0.0, run_records={"a": third, "b": one})], planned=8)
    # Another input may differ: it can be what the change is.
    rebuilt = one | {"inputs": one["inputs"] | {"kb": "other"}}
    assert len(decide([comparison("a", 0.5, 0.0, run_records={"a": one, "b": rebuilt})], 8)) == 1
    # Scored again by one question file: decided only when that file is the runs' own,
    # and the code that scored is a commit.
    both = {"a": one, "b": one}

    def scored_again(**changes) -> dict:
        return {"answer_keys": {"scored_with": "q", "scored_at_commit": "abc"} | changes}

    here = [comparison("a", 0.5, 0.0, run_records=both, **scored_again())]
    assert len(decide(here, 8, at="abc")) == 1
    # One rule for all that is decided, and it is the rule of the checkout deciding: not
    # a comparison scored here beside one that used its runs' own scores from another
    # commit, nor two runs scored at two commits, nor a run resumed over two commits
    # and never scored again, nor scores that all come from one other commit.
    one_commit = "The scores compared are from .* and this checkout is at sss"
    with pytest.raises(SystemExit, match=one_commit):
        decide(here, 8)
    with pytest.raises(SystemExit, match=one_commit):
        earlier = {"a": base | {"rescored_at": ["ttt"]}, "b": base | {"rescored_at": ["ttt"]}}
        decide([comparison("a", 0.5, 0.0, run_records=earlier)], planned=8)
    assert len(decide([comparison("a", 0.5, 0.0, run_records=earlier)], 8, at="ttt")) == 1
    for not_a_commit in ("sss-changed", None, ""):
        with pytest.raises(SystemExit, match="not at a commit with no changes in it"):
            decide([comparison("a", 0.5, 0.0)], 8, at=not_a_commit)
    with pytest.raises(SystemExit, match=one_commit):
        here = comparison("a", 0.5, 0.0, run_records=both, **scored_again())
        decide([here, comparison("b", 0.5, 0.0, run_records=both)], planned=8)
    with pytest.raises(SystemExit, match=one_commit):
        later = {"a": base, "b": base | {"rescored_at": ["sss", "ttt"]}}
        decide([comparison("a", 0.5, 0.0, run_records=later)], planned=8)
    with pytest.raises(SystemExit, match=one_commit):
        never = {key: value for key, value in base.items() if key != "rescored_at"}
        both_never = {
            "a": never | {"commits": ["aaa", "bbb"]},
            "b": never | {"commits": ["aaa", "bbb"]},
        }
        decide([comparison("a", 0.5, 0.0, run_records=both_never)], planned=8)
    with pytest.raises(SystemExit, match=one_commit):
        other_rule = {"a": base | {"rescored_at": ["ttt"]}, "b": base | {"rescored_at": ["ttt"]}}
        decide([comparison("a", 0.5, 0.0), comparison("b", 0.5, 0.0, run_records=other_rule)], 8)
    # Two runs made at one commit and never scored again are scored by one rule.
    made_once = {key: value for key, value in base.items() if key != "rescored_at"}
    once = [comparison("a", 0.5, 0.0, run_records={"a": made_once, "b": made_once})]
    assert len(decide(once, 8, at="aaa")) == 1
    with pytest.raises(SystemExit, match=one_commit):
        decide(once, 8)
    with pytest.raises(SystemExit, match="another question file than its runs'"):
        again = scored_again(scored_with="other")
        decide([comparison("a", 0.5, 0.0, run_records=both, **again)], planned=8)
    for commit in ("abc-changed", None):
        with pytest.raises(SystemExit, match="code that is not a commit"):
            again = scored_again(scored_at_commit=commit)
            decide([comparison("a", 0.5, 0.0, run_records=both, **again)], planned=8)
    # Replies and scores have to come from a commit: every commit of the run, and the
    # last rescore.
    for untraceable in (
        {"rescored_at": ["abc", "def-changed"]},
        {"rescored_at": ["abc", None]},
        {"commits": ["aaa", "bbb-changed"]},
        {"commits": ["aaa-changed", "bbb"]},
        {"commits": ["aaa-changed"], "rescored_at": ["abc"]},
        {"commits": [None]},
        {"commits": []},
    ):
        with pytest.raises(SystemExit, match="made, or last scored, by code that is not a commit"):
            rescored = {"a": base, "b": base | untraceable}
            decide([comparison("a", 0.5, 0.0, run_records=rescored)], planned=8)
    # A later rescore from a commit replaces the scores of an earlier one that was not.
    again = base | {"rescored_at": ["abc-changed", "def"]}
    rescored = {"a": again, "b": base | {"rescored_at": ["def"]}}
    assert len(decide([comparison("a", 0.5, 0.0, run_records=rescored)], 8, at="def")) == 1
    with pytest.raises(SystemExit, match="does not cover all its rows"):
        partly = {"a": base, "b": base | {"not_recorded": "The first 9 rows..."}}
        decide([comparison("a", 0.5, 0.0, run_records=partly)], planned=8)
    with pytest.raises(SystemExit, match="no run.json"):
        decide([comparison("a", 0.5, 0.0, run_records={"a": None, "b": None})], planned=8)
    with pytest.raises(SystemExit, match="Write it again"):
        decide([{"questions": 1}], planned=8)
    with pytest.raises(SystemExit, match="nothing to decide"):
        decide([], planned=8)
    with pytest.raises(SystemExit, match="only 8 were planned"):
        decide([comparison(str(n), 0.5, 0.0) for n in range(9)], planned=8)


def test_the_grouped_test_is_weaker_than_mcnemar_when_repeats_move_together(tmp_path):
    module = script("compare_runs")
    module.FLIPS = 5000

    def run(correct: list) -> dict:
        return {
            str(i): {"correct": c, "expected": "answer", "action": "answer"}
            for i, c in enumerate(correct)
        }

    # Forty questions in ten groups of four; three whole groups gain and nothing else moves.
    a, b = run([False] * 40), run([True] * 12 + [False] * 28)
    keys = {str(i): f"key-{i // 4}" for i in range(40)}
    alone, grouped = module.compare(a, b), module.compare(a, b, keys)
    assert alone["mcnemar_exact_p"] == grouped["mcnemar_exact_p"] < 0.001
    assert alone["grouped_sign_flip_p"] < 0.01
    assert grouped["grouped_sign_flip_p"] > 0.2
    same = module.compare(a, a)
    assert same["grouped_sign_flip_p"] == 1.0
    assert same["difference_95_interval"] == [0.0, 0.0]
    # One group with nothing differing has an interval too: every resample gives no difference.
    assert module.compare(run([True]), run([True]))["difference_95_interval"] == [0.0, 0.0]
    # Where every group gains, the test gives the smallest p-value it can: 2 in one more
    # than the number of flips, which this test has set lower than a real comparison's.
    all_gain = module.compare(a, run([True] * 40))
    assert all_gain["grouped_sign_flip_p"] == 2 / (module.FLIPS + 1) == 2 / 5001
    assert module.SMALLEST_P == 2 / 100_001
    # Two groups can be resampled, so they have an interval; one cannot.
    two = module.compare(run([False] * 4), run([True, True, True, False]), {"0": "x", "1": "x"})
    assert two["groups_resampled"] == 3
    pair = {"0": "x", "1": "x", "2": "y", "3": "y"}
    two = module.compare(run([False] * 4), run([True, True, True, False]), pair)
    low, high = two["difference_95_interval"]
    assert two["groups_resampled"] == 2 and 0.0 <= low <= 0.75 <= high <= 1.0
    one = module.compare(run([False] * 4), run([True, True, True, False]), dict.fromkeys(pair, "x"))
    assert (one["difference_95_interval"], one["grouped_sign_flip_p"]) == (None, 1.0)
    # The same comparison within each kind of question. A decline question gained and
    # one lost; of the two to hand off one is unscored in a run, and one kind has no
    # scored question at all.
    more = {
        "d1": ("decline", False, True), "d2": ("decline", True, False),
        "d3": ("decline", True, True), "h1": ("hand_off", False, True),
        "h2": ("hand_off", None, True), "n1": ("none", None, None),
    }  # fmt: skip
    for name, (expected, in_a, in_b) in more.items():
        a[name] = {"correct": in_a, "expected": expected, "action": "answer"}
        b[name] = {"correct": in_b, "expected": expected, "action": "answer"}
    kinds = module.by_what_was_expected(a, b, keys, draws=500)
    assert list(kinds) == ["answer", "decline", "hand_off", "none"]
    assert list(kinds["answer"]) == [
        *("questions", "groups_resampled", "correct_a", "correct_b", "right_in_a_only"),
        *("right_in_b_only", "difference_b_minus_a", "difference_95_interval"),
        "grouped_sign_flip_p",
    ]
    for name in ("questions", "right_in_b_only", "difference_b_minus_a", "grouped_sign_flip_p"):
        assert kinds["answer"][name] == grouped[name]
    assert (kinds["answer"]["questions"], kinds["answer"]["right_in_b_only"]) == (40, 12)
    decline = kinds["decline"]
    assert (decline["questions"], decline["right_in_a_only"], decline["right_in_b_only"]) == (
        *(3, 1, 1),
    )
    assert decline["difference_b_minus_a"] == 0.0 and decline["grouped_sign_flip_p"] == 1.0
    # One question is one group: there is nothing to resample, so no interval and no test.
    hand_off = kinds["hand_off"]
    assert (hand_off["questions"], hand_off["difference_b_minus_a"]) == (1, 1.0)
    assert (hand_off["difference_95_interval"], hand_off["grouped_sign_flip_p"]) == (None, 1.0)
    assert kinds["none"] == {"questions": 0}
    # The counts by kind add up to the whole comparison's.
    whole = module.compare(a, b, keys, draws=500)
    for name in ("questions", "right_in_a_only", "right_in_b_only"):
        assert sum(kind.get(name, 0) for kind in kinds.values()) == whole[name]
    for name in more:
        del a[name], b[name]
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        "".join(
            json.dumps({"id": str(i), "split": "development" if i < 30 else "held_out"}) + "\n"
            for i in range(50)
        )
    )
    assert module.coverage(a, b, questions) == {
        "development_questions": 30,
        "of": 30,
        "other_questions": 10,
    }


def test_a_folder_of_comparisons_is_read_and_an_empty_one_stops(tmp_path):
    module = script("decide_changes")
    with pytest.raises(SystemExit, match="No compare"):
        module.files([tmp_path])
    (tmp_path / "empty").mkdir()
    for name in ("compare-b.json", "compare-a.json", "other.json"):
        (tmp_path / name).write_text("{}")
    assert [file.name for file in module.files([tmp_path])] == ["compare-a.json", "compare-b.json"]
    with pytest.raises(SystemExit, match="empty"):
        module.files([tmp_path / "compare-a.json", tmp_path / "empty"])
    assert module.decide([comparison("x", 0.0001, 0.03)], module.PLANNED, "sss")["x"] == {
        "baseline": "baseline",
        "scored_at_commit": "sss",
        "questions_scored_in_both": 3400,
        "difference_b_minus_a": 0.03,
        "difference_95_interval": [pytest.approx(0.01), 0.05],
        "grouped_sign_flip_p": 0.0001,
        "holm_adjusted_p": pytest.approx(0.0006),
        "accepted": True,
    }


def test_the_decision_is_made_at_the_commit_of_the_checkout_it_is_run_in(
    tmp_path, monkeypatch, capsys
):
    module = script("decide_changes")
    file = tmp_path / "compare-x.json"
    file.write_text(json.dumps(comparison("x", 0.0001, 0.03)))
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", str(file)])
    monkeypatch.setattr(module, "commit", lambda: "sss")
    module.main()
    assert json.loads(capsys.readouterr().out)["x"]["scored_at_commit"] == "sss"
    monkeypatch.setattr(module, "commit", lambda: "ttt")
    with pytest.raises(SystemExit, match="this checkout is at ttt"):
        module.main()


def test_the_decision_carries_a_record_of_what_it_was_made_from(tmp_path, monkeypatch, capsys):
    import hashlib
    import importlib.metadata

    module = script("decide_changes")
    monkeypatch.setattr(module, "commit", lambda: "sss")
    given = [comparison("x", 0.0004, 0.03), comparison("worse", 0.0001, -0.03)]
    given.append(comparison("y", 0.02, 0.02))
    files = []
    for made in given:
        files.append(tmp_path / f"compare-{made['runs']['b']}.json")
        files[-1].write_text(json.dumps(made))
    out = tmp_path / "decisions" / "decided.json"
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", *map(str, files), "--out", str(out)])
    module.main()
    text = capsys.readouterr().out
    assert out.read_text() == text
    result = json.loads(text)
    # The decisions are what they were, each under its change's name, after the record.
    decided = module.decide(given, module.PLANNED, "sss")
    assert list(result) == ["record", "x", "worse", "y"]
    assert {name: result[name] for name in decided} == decided
    # What was printed before the record was kept is still printed, line for line, and
    # the record's lines are the only ones added.
    before = json.dumps(decided, indent=2) + "\n"
    assert text.startswith('{\n  "record": {\n')
    assert "{\n" + text[text.index('  "x": {') :] == before
    record = result["record"]
    assert (record["alpha"], record["planned_changes"], record["changes_compared"]) == (0.05, 6, 3)
    assert record["decided_at_commit"] == "sss"
    assert record["comparisons"] == [
        {
            "file": file.name,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "change": made["runs"]["b"],
            "scores_from_commit": "sss",
        }
        for file, made in zip(files, given, strict=True)
    ]
    assert record["worked_out_with"] == {
        "python": sys.version.split()[0],
        "numpy": importlib.metadata.version("numpy"),
        "statsmodels": importlib.metadata.version("statsmodels"),
    }
    # The p-values are read from the files, with the floor of the test where a file
    # states it and how a p-value at the floor is written.
    assert "comparison files" in record["p_values"]["read_from"]
    assert record["p_values"]["smallest_grouped_p"] == []
    assert "below 0.0001" in record["p_values"]["read_with"]
    floor = module.record(
        files[:1], [given[0] | {"smallest_grouped_p": 2e-05}], decided, module.PLANNED, "sss"
    )
    assert floor["p_values"]["smallest_grouped_p"] == [2e-05]
    # Holm's steps, the smallest p-value first, each at 5% over the changes still to
    # test. The three planned changes with no comparison take the last steps.
    steps = record["holm_steps"]
    assert [step["step"] for step in steps] == [1, 2, 3, 4, 5, 6]
    assert [step["tested_at"] for step in steps] == [0.05 / n for n in (6, 5, 4, 3, 2, 1)]
    assert [step["change"] for step in steps] == ["worse", "x", "y", None, None, None]
    assert [step["grouped_sign_flip_p"] for step in steps] == [0.0001, 0.0004, 0.02, 1.0, 1.0, 1.0]
    # 0.02 is above 5% over four, and nothing after a step that failed is passed.
    assert [step["passed"] for step in steps] == [True, True, False, False, False, False]
    # A step passed is not a change accepted: the one that is worse passed its step.
    assert [result[name]["accepted"] for name in ("worse", "x", "y")] == [False, True, False]
    # The file is not written over, whether it is an earlier decision or a comparison.
    with pytest.raises(SystemExit, match="decided.json is already there, and is not written"):
        module.main()
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", str(files[0]), "--out", str(files[0])])
    with pytest.raises(SystemExit, match="is already there, and is not written over"):
        module.main()
    assert json.loads(files[0].read_text()) == given[0]
    # Nothing is written where nothing is decided.
    monkeypatch.setattr(module, "commit", lambda: "ttt")
    nothing = tmp_path / "nothing.json"
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", str(files[0]), "--out", str(nothing)])
    with pytest.raises(SystemExit, match="this checkout is at ttt"):
        module.main()
    assert not nothing.exists()
    # A run folder named as the record is could not be told from it.
    monkeypatch.setattr(module, "commit", lambda: "sss")
    named = tmp_path / "named.json"
    named.write_text(json.dumps(comparison("record", 0.5, 0.0)))
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", str(named)])
    with pytest.raises(SystemExit, match="A change is named record"):
        module.main()


def test_a_comparison_is_decided_the_same_with_questions_left_out_in_a_block_of_its_own(
    tmp_path, monkeypatch, capsys
):
    module = script("decide_changes")
    monkeypatch.setattr(module, "commit", lambda: "sss")
    floor = {"smallest_grouped_p": 2e-05}
    given = [comparison("x", 0.0004, 0.03, **floor), comparison("worse", 0.0001, -0.03, **floor)]
    given.append(comparison("y", 0.02, 0.02, **floor))

    def left_out(made: dict) -> dict:
        """What `compare_runs.py --without-known-defects` adds: a second comparison, which
        here says the opposite of the first in everything the rule reads."""
        turned = {
            "questions": 3327,
            "grouped_sign_flip_p": 1.0 if made["grouped_sign_flip_p"] < 0.01 else 2e-05,
            "difference_b_minus_a": -made["difference_b_minus_a"],
            "difference_95_interval": [-0.5, 0.5],
            "smallest_grouped_p": 0.5,
            "covers": {"development_questions": 1, "of": 3500, "other_questions": 9},
            "runs": {"a": "another", "b": "other"},
            "run_records": {"a": None, "b": None},
        }
        return made | {"without_known_defects": turned}

    with_block = [left_out(made) for made in given]
    decided = module.decide(given, module.PLANNED, "sss")
    assert module.decide(with_block, module.PLANNED, "sss") == decided
    assert [made["accepted"] for made in decided.values()] == [True, False, False]
    # The same through the command: nothing differs but the hash of each file read.
    results = []
    for name, comparisons in (("plain", given), ("with-block", with_block)):
        (tmp_path / name).mkdir()
        files = []
        for made in comparisons:
            files.append(tmp_path / name / f"compare-{made['runs']['b']}.json")
            files[-1].write_text(json.dumps(made))
        monkeypatch.setattr(sys, "argv", ["decide_changes.py", *map(str, files)])
        module.main()
        results.append(json.loads(capsys.readouterr().out))
    hashes = [[file.pop("sha256") for file in r["record"]["comparisons"]] for r in results]
    assert results[0] == results[1]
    assert all(one != other for one, other in zip(*hashes, strict=True))
    assert results[1]["record"]["p_values"]["smallest_grouped_p"] == [2e-05]


def test_each_step_of_the_correction_is_passed_as_the_adjusted_p_value_says():
    module = script("decide_changes")

    def steps(p_values: list[float], planned: int) -> list[dict]:
        given = [comparison(f"c{n}", p, 0.03) for n, p in enumerate(p_values)]
        return module.holm_steps(module.decide(given, planned, "sss"), planned)

    def one_by_one(found: list[dict]) -> list[bool]:
        # Holm as it is described: from the smallest p-value up, and no step is passed
        # after one that was not.
        passed, so_far = [], True
        for step in found:
            so_far = so_far and step["grouped_sign_flip_p"] <= step["tested_at"]
            passed.append(so_far)
        return passed

    for p_values, planned in (
        ([0.0001, 0.02, 0.0004], 6),
        ([0.03, 0.001, 0.02, 0.012], 4),
        ([0.04], 1),
        ([0.06], 1),
        ([0.0001, 0.007145], 8),
        ([0.5, 0.0001, 0.0001], 6),
        ([1.0, 0.2], 3),
    ):
        found = steps(p_values, planned)
        assert len(found) == planned
        assert [step["grouped_sign_flip_p"] for step in found] == sorted(
            p_values + [1.0] * (planned - len(p_values))
        )
        assert [step["passed"] for step in found] == one_by_one(found)
    # Changes with the same p-value take their steps in the order given. Whichever is
    # first, both pass or neither does: the stricter level is asked of the first, and
    # the second cannot pass unless the first did.
    tied = steps([0.009, 0.0001, 0.009], 6)
    assert [step["change"] for step in tied[:3]] == ["c1", "c0", "c2"]
    assert [step["passed"] for step in tied[:3]] == [True, True, True]
    tied = steps([0.0099, 0.0001, 0.0099], 6)
    assert [step["tested_at"] for step in tied[1:3]] == [0.05 / 5, 0.05 / 4]
    assert [step["passed"] for step in tied[:3]] == [True, True, True]
    tied = steps([0.011, 0.0001, 0.011], 6)
    assert [step["passed"] for step in tied[:3]] == [True, False, False]
    # A change that was compared and has a p-value of 1 comes before a planned one that
    # was not compared, and keeps its name.
    assert [step["change"] for step in steps([1.0, 0.2], 3)] == ["c1", "c0", None]


def test_a_folder_is_decided_whole_or_not_at_all(tmp_path, monkeypatch, capsys):
    module = script("decide_changes")
    monkeypatch.setattr(module, "commit", lambda: "sss")
    runs = tmp_path / "the runs"
    runs.mkdir()
    earlier = {
        "a": SCORED | {"commits": ["aaa"], "rescored_at": ["sss", "ttt"]},
        "b": SCORED | {"commits": ["bbb"], "rescored_at": ["ttt"]},
    }
    half = {
        "a": SCORED | {"commits": ["aaa"]},
        "b": SCORED | {"commits": ["bbb"], "rescored_at": []},
    }
    held = {
        "compare-x-at-sss.json": comparison("x", 0.0001, 0.03),
        "compare-y-at-sss.json": comparison("y", 0.02, 0.02),
    }
    for name, made in held.items():
        (runs / name).write_text(json.dumps(made))
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", str(runs)])
    module.main()
    whole = json.loads(capsys.readouterr().out)
    assert list(whole) == ["record", "x", "y"]
    assert [made["file"] for made in whole["record"]["comparisons"]] == list(held)
    # The folder keeps the comparisons of earlier commits beside the new ones. None is
    # left out without a word and the rest decided: nothing is decided, each such file
    # is named with its reason, and the files that could be given by name are listed.
    others = {
        "compare-x-at-ttt.json": comparison("x", 0.0001, 0.03, run_records=earlier),
        "compare-half.json": comparison("z", 0.0001, 0.03, run_records=half),
        "compare-old.json": {"runs": {"a": "baseline", "b": "w"}, "questions": 300},
        "compare-none.json": comparison("v", 0.5, 0.0, run_records={"a": None, "b": None}),
        "compare-list.json": [1, 2],
        # Run records that are not the two a comparison holds.
        "compare-one-side.json": comparison("u", 0.5, 0.0, run_records={"a": SCORED}),
        "compare-not-records.json": comparison("t", 0.5, 0.0, run_records={"a": 5, "b": 5}),
    }
    for name, made in others.items():
        (runs / name).write_text(json.dumps(made))
    (runs / "compare-cut.json").write_text('{"runs": ')
    (runs / "compare-bytes.json").write_bytes(b"\xff\xfe{}")
    with pytest.raises(SystemExit) as stopped:
        module.main()
    said = str(stopped.value)
    assert said.startswith(f"Nothing is decided from {runs}: 9 of its 11 compare-*.json files")
    assert "  compare-one-side.json: it is not a comparison\n" in said
    assert "  compare-not-records.json: it is not a comparison\n" in said
    assert "  compare-bytes.json: it is not JSON\n" in said
    assert "this checkout's commit (sss)" in said
    assert "  compare-x-at-ttt.json: its scores are from ttt\n" in said
    # One run scored at this commit and one that was not is not a comparison at it.
    assert "  compare-half.json: its scores are from bbb, sss\n" in said
    assert "  compare-old.json: it lacks run_records, covers, grouped_sign_flip_p\n" in said
    assert "  compare-none.json: its scores are from a run whose record names no commit\n" in said
    assert "  compare-list.json: it is not a comparison\n" in said
    assert "  compare-cut.json: it is not JSON\n" in said
    fit = said[said.index("Give the ones to decide by name:") :].splitlines()[1:]
    # Each is quoted, so that a path with a space in it can be pasted as it is.
    assert fit == [f"  '{runs / name}'" for name in held]
    assert capsys.readouterr().out == ""
    # Given by name, the same two are decided as before, whatever else the folder holds.
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", *(str(runs / name) for name in held)])
    module.main()
    assert json.loads(capsys.readouterr().out) == whole
    # A file given by name is held to every stop of the decision as it was.
    by_name = ["decide_changes.py", str(runs / "compare-x-at-sss.json")]
    monkeypatch.setattr(sys, "argv", [*by_name, str(runs / "compare-half.json")])
    with pytest.raises(SystemExit, match="The scores compared are from .* this checkout is at sss"):
        module.main()
    monkeypatch.setattr(sys, "argv", [*by_name, str(runs / "compare-old.json")])
    with pytest.raises(SystemExit, match="A comparison lacks run_records"):
        module.main()
    # A folder with no file from this commit says so, and one beside files given by
    # name is still looked through.
    old = tmp_path / "old"
    old.mkdir()
    (old / "compare-x-at-ttt.json").write_text(json.dumps(others["compare-x-at-ttt.json"]))
    monkeypatch.setattr(sys, "argv", [*by_name, str(old)])
    with pytest.raises(SystemExit, match="None of its files holds scores from this commit"):
        module.main()
    # From a checkout with changes in it nothing is decided, and that is what is said:
    # no file's scores are from such a checkout, so the files are not blamed for it.
    monkeypatch.setattr(module, "commit", lambda: "sss-changed")
    monkeypatch.setattr(sys, "argv", ["decide_changes.py", str(runs)])
    with pytest.raises(SystemExit, match="not at a commit with no changes in it"):
        module.main()


def test_questions_are_taken_from_one_split_and_reworded_from_several_files(tmp_path):
    rows = [
        question(id="q-1"),
        question(id="q-2", type="unknown_product", expected="decline"),
        question(id="q-3", type="hand_off", expected="hand_off"),
        question(id="q-4"),
        question(id="q-5", split="held_out"),
    ]
    questions = tmp_path / "questions.jsonl"
    questions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    answers, declines = tmp_path / "answers.jsonl", tmp_path / "declines.jsonl"
    answers.write_text(json.dumps({"id": "q-1", "text": "What's Mobile Core a month?"}) + "\n")
    declines.write_text(json.dumps({"id": "q-2", "text": "Got a Mobile Ultra plan?"}) + "\n")

    loaded = baseline.load_questions(questions, None, [answers, declines], "development")
    assert [(q["id"], q["wording"]) for q in loaded] == [
        ("q-1", "reworded"),
        ("q-2", "reworded"),
        ("q-3", "written by hand"),
        ("q-4", "template"),
    ]
    assert loaded[0]["text"] == "What's Mobile Core a month?"
    assert loaded[3]["text"] == question()["text"]
    assert len(baseline.load_questions(questions, None, None)) == 5
    assert [q["id"] for q in baseline.load_questions(questions, None, None, "held_out")] == ["q-5"]

    with pytest.raises(SystemExit, match="q-1 is reworded in more than one"):
        baseline.load_questions(questions, None, [answers, answers])
    twice = tmp_path / "twice.jsonl"
    twice.write_text(answers.read_text() * 2)
    with pytest.raises(SystemExit, match="q-1 is in .*twice.jsonl twice"):
        baseline.load_questions(questions, None, [twice])
    # A file that rewords none of the questions asked: an empty one, or one for other questions.
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(SystemExit, match="empty.jsonl rewords none"):
        baseline.load_questions(questions, None, [answers, empty], "development")
    with pytest.raises(SystemExit, match="answers.jsonl rewords none"):
        baseline.load_questions(questions, None, [answers], "held_out")


def test_the_run_record_names_each_wording_file_and_the_split_only_when_given(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert baseline.wording_inputs(None) == {}
    assert baseline.wording_inputs([first]) == {"wording": first}
    assert baseline.wording_inputs([first, second]) == {"wording": first, "wording_2": second}
    assert baseline.chosen(argparse.Namespace(subset="smoke", split=None)) == {"subset": "smoke"}
    assert baseline.chosen(argparse.Namespace(subset=None, split="development")) == {
        "subset": None,
        "split": "development",
    }


def test_rescoring_keeps_the_run_record_and_says_it_was_rescored(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline.provenance, "commit", lambda: "abc")
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(question()) + "\n")
    out = tmp_path / "run"
    out.mkdir()
    record = {
        "models": {"m": "1"},
        "inputs": {"questions": baseline.provenance.file_hash(questions)},
        "settings": {
            "model": "m",
            "prompt": "strict-hand-off",
            "retriever": "hybrid",
            "num_ctx": 8192,
            "top_k": 3,
            "subset": "smoke",
        },
        "commits": ["old"],
    }
    (out / "run.json").write_text(json.dumps(record))
    row = {
        "id": "q-1",
        "type": "lookup",
        "expected": "answer",
        "action": "answer",
        "reply": "It is £16 a month.",
        "correct": False,
        "right_action": True,
        "failure": None,
        "first_token_s": 1.0,
        "prompt_tokens": 800,
        "all_needs_retrieved": True,
        "wording": "template",
    }
    (out / "results.jsonl").write_text(json.dumps(row) + "\n")
    # The command line is not asked for the prompt or the retriever the run was made with.
    args = argparse.Namespace(questions=questions, out=out)
    summary = baseline.rescore(args)
    made = record | {"rescored_at": ["abc"]}
    assert summary["produced_by"] == made
    assert json.loads((out / "run.json").read_text()) == made
    assert summary["rescored_at_commit"] == "abc"
    assert json.loads((out / "results.jsonl").read_text())["correct"] is True
    assert (summary["model"], summary["prompt"], summary["retriever"], summary["top_k"]) == (
        "m",
        "strict-hand-off",
        "hybrid",
        3,
    )
    # The record is from before thinking was kept, so the summary does not claim either way.
    assert "thinking" not in summary
    # One that has it is shown with it.
    record["settings"]["thinking"] = True
    (out / "run.json").write_text(json.dumps(record | {"rescored_at": ["abc"]}))
    assert baseline.rescore(args)["thinking"] is True


def test_rescoring_stops_on_a_question_file_the_run_was_not_made_from(tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(question()) + "\n")
    out = tmp_path / "run"
    out.mkdir()
    made_from = baseline.provenance.file_hash(questions)
    (out / "run.json").write_text(json.dumps({"inputs": {"questions": made_from}}))
    row = {"id": "q-1", "action": "answer", "reply": "It is 16 a month."}
    (out / "results.jsonl").write_text(json.dumps(row) + "\n")
    # The same question with its key rebuilt: the saved reply would be scored by another key.
    questions.write_text(json.dumps(question(answer_text="£16.00")) + "\n")
    args = argparse.Namespace(questions=questions, out=out)
    with pytest.raises(SystemExit, match="not the questions file this run was made from"):
        baseline.rescore(args)
    assert json.loads((out / "results.jsonl").read_text()) == row
    # A run from before records were kept: nothing says what it was made from.
    (out / "run.json").unlink()
    with pytest.raises(SystemExit, match="has no run.json"):
        baseline.rescore(args)
    assert json.loads((out / "results.jsonl").read_text()) == row
