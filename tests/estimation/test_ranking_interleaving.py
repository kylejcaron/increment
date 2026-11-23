"""Only clicks on an exclusive displayed candidate credit a ranking."""

from dataclasses import replace

import pytest

from increment.errors import CodedError
from increment.estimators import InterleavedQuery, estimate_ranking_credit

_QUERY = InterleavedQuery(
    unit_id="q",
    candidates_a=("a", "b", "c", "d"),
    candidates_b=("b", "e", "a", "f"),
    first_chooser="A",
    displayed=("a", "b", "c", "e"),
    first_click="c",
)


def test_shared_clicks_and_no_clicks_stay_in_the_mean_denominator():
    clicks = ("c", "c", "c", "e", "b", None)
    queries = [replace(_QUERY, unit_id=str(i), first_click=click) for i, click in enumerate(clicks)]
    result = estimate_ranking_credit(queries, positions=4)
    assert (result.a_credits, result.b_credits, result.neutral) == (3, 1, 2)
    assert result.mean_credit == pytest.approx(1 / 3)
    assert result.a_fraction_among_credited == pytest.approx(3 / 4)
    assert result.inference_unavailable_reason == "credit_symmetry_not_established"


def test_recorded_start_changes_replay_but_not_exclusive_membership():
    query = replace(_QUERY, first_chooser="B", displayed=("b", "a", "e", "c"))
    result = estimate_ranking_credit([query], positions=4)
    assert result.mean_credit == pytest.approx(1)
    with pytest.raises(CodedError) as exc:
        estimate_ranking_credit([replace(query, displayed=_QUERY.displayed)], positions=4)
    assert exc.value.code == "estimation.ranking_interleaving.display_mismatch"


def test_exhausting_the_other_list_does_not_fake_symmetric_credit():
    query = replace(_QUERY, candidates_a=("c", "d"), candidates_b=(), displayed=("c", "d"))
    rows = [query, replace(query, unit_id="second", first_chooser="B")]
    result = estimate_ranking_credit(rows, positions=10)
    assert (result.a_credits, result.b_credits) == (2, 0)
    assert result.inference_unavailable_reason == "credit_symmetry_not_established"


def test_repeated_query_unit_is_not_an_independent_observation():
    with pytest.raises(CodedError) as exc:
        estimate_ranking_credit([_QUERY, replace(_QUERY, first_click="e")], positions=4)
    assert exc.value.code == "estimation.ranking_interleaving.duplicate_unit"
