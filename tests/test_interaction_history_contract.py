"""Shared-history declarations preserve the source mapping before acquisition."""

from datetime import UTC, datetime

import pytest

from increment.errors import CodedError
from increment.semantics.interaction_history import InteractionHistory, InteractionTable

_COVERED = datetime(2025, 10, 1, tzinfo=UTC)


def _history(roles=None):
    return InteractionHistory(
        source_id="shared-assignments",
        unit_namespace="account",
        eligibility=InteractionTable(("facts", "analytics", "eligibility"), _COVERED, roles or {}),
        decisions=InteractionTable(("facts", "analytics", "decisions"), _COVERED),
        deliveries=InteractionTable(("facts", "analytics", "deliveries"), _COVERED),
        archives=InteractionTable(("facts", "analytics", "archives"), _COVERED),
    )


def test_history_mapping_does_not_change_when_the_callers_role_map_changes():
    roles = {"unit_id": "account_id"}
    history = _history(roles)
    original = history.mapping_sha256
    roles["unit_id"] = "wrong_account"
    assert history.mapping_sha256 == original
    assert history.eligibility.roles["unit_id"] == "account_id"
    with pytest.raises(TypeError):
        history.eligibility.roles["unit_id"] = "another_account"


def test_explicit_default_columns_and_implicit_columns_identify_the_same_mapping():
    assert _history().mapping_sha256 == _history({"unit_id": "unit_id"}).mapping_sha256


@pytest.mark.parametrize(
    "roles",
    [{"unknown_role": "x"}, {"unit_id": "experiment_id"}, {"unit_id": "\ud800"}],
)
def test_invalid_roles_refuse_before_a_source_is_needed(roles):
    with pytest.raises(CodedError) as error:
        _history(roles)
    assert error.value.code == "overlap.scan.invalid"


def test_a_column_role_from_another_feed_is_not_an_eligibility_mapping():
    with pytest.raises(CodedError) as error:
        _history({"delivered_arm": "variant"})
    assert error.value.code == "overlap.scan.invalid"


def test_history_coverage_requires_an_aware_timestamp():
    with pytest.raises(CodedError) as error:
        InteractionTable(("facts", "analytics", "eligibility"), datetime(2025, 10, 1))
    assert error.value.code == "overlap.scan.invalid"
