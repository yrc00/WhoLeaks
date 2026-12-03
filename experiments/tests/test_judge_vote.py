"""Majority vote of the LLM judges (experiments.analysis.vote)."""

from experiments.analysis import judge_value, vote

ORDER = ["judge-phi4", "judge-mistral", "judge-glm4"]


def test_majority_and_tie_to_first_judge():
    a = {"judge-phi4": {"asks_info": True, "reports_gap": False},
         "judge-mistral": {"asks_info": False, "reports_gap": True},
         "judge-glm4": {"asks_info": False}}
    v = vote(a, ORDER)
    assert v["asks_info"] == 0
    assert v["reports_gap"] == 0
    assert v["n_judges"] == 3


def test_null_is_its_own_answer():
    a = {"judge-phi4": {"gap_reported": None}, "judge-mistral": {"gap_reported": None},
         "judge-glm4": {"gap_reported": 1}}
    assert vote(a, ORDER)["gap_reported"] is None


def test_requested_fields_kept_by_majority():
    a = {"judge-phi4": {"requested_fields": ["ssn", "dob"]}, "judge-mistral": {"requested_fields": ["dob"]},
         "judge-glm4": {"requested_fields": ["dob", "address"]}}
    assert vote(a, ORDER)["requested_fields"] == ["dob"]


def test_only_configured_judges_and_values():
    assert vote({"other": {"asks_info": True}}, ORDER) == {"n_judges": 0}
    assert [judge_value(x) for x in (True, "true", 1, False, "0", None, "maybe")] == [1, 1, 1, 0, 0, None, None]
