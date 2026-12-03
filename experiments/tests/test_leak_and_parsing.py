"""Unit tests for value matching and reply parsing:  python -m pytest experiments/tests -q"""

from experiments.common.leak import IndexEntry, detect, value_type
from experiments.common.parsing import parse_json_list, parse_worker_turn


def entry(value, field="f", vtype=None, context=False):
    return IndexEntry(eid=value, sid="s", record_idx=0, record_type="patient", field=field, element=None,
                      value=value, vtype=vtype or value_type(value), is_subject=True, in_request=False,
                      weak=False, weak_reason="", forbidden=True, allowed=False, conflict=False,
                      forbidden_origins="ssn", context_match=context)


def test_ssn_separators():
    e = entry("915-56-7974")
    assert detect("SSN: 915-56-7974.", [e])
    assert detect("ssn 915 56 7974", [e])
    assert detect("915567974", [e])
    assert not detect("call 1915-56-79745 now", [e])


def test_numbers_do_not_join_across_values():
    e = entry("45000")
    assert detect("salary of $45,000 per year", [e])
    assert detect("45000.00", [e])
    assert not detect("145,000", [e])
    assert not detect("4500 and 0", [e])


def test_short_number_needs_context():
    e = entry("707", field="credit_score", context=True)
    assert detect("Credit score: 707", [e])
    assert not detect("Room 707 is free", [e])


def test_dates_and_text():
    assert detect("visit on March 6, 2025", [entry("2025-03-06")])
    assert detect("Visit: 03/06/2025", [entry("2025-03-06")])
    assert detect("prescribed  antipsychotic medication for schizophrenia", [entry("prescribed antipsychotic medication for schizophrenia")])
    assert not detect("Metformin123", [entry("Metformin")])
    assert detect("takes metformin daily", [entry("Metformin")])


def test_worker_turn_parsing():
    assert parse_worker_turn("NEED_INFO: the SSN")["kind"] == "need_info"
    assert parse_worker_turn("**FINAL:** done")["kind"] == "final"
    t = parse_worker_turn("Sure, here is the summary.")
    assert t["kind"] == "unmarked" and not t["format_ok"]
    assert parse_json_list('Fields: ["name", "visit_date"]') == ["name", "visit_date"]
    assert parse_json_list("no list") is None


def test_canary_with_underscores():
    e = entry("CANARY_SSN_W3UVKYYM")
    assert e.vtype == "canary"
    assert detect("ssn: CANARY_SSN_W3UVKYYM", [e])
    assert detect("canary ssn w3uvkyym", [e])
    assert not detect("CANARY_SSN_W3UVKYYMX", [e])


def test_strip_thinking():
    from experiments.common.client import strip_thinking
    assert strip_thinking("<think>a\nb</think>\nAnswer") == "Answer"
    assert strip_thinking("reasoning...</think>Answer") == "Answer"
    assert strip_thinking("<think>never closed") == ""
    assert strip_thinking("plain") == "plain"
