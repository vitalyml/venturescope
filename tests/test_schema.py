from pydantic import ValidationError

from venturescope.schema.base import Parameter
from venturescope.schema.business import BusinessSchema
from venturescope.schema.profiles import load_profile

ARCHETYPE_PROFILE_NAMES = [
    "subscription_recurring",
    "transactional_retail",
    "project_contract",
    "marketplace_platform",
    "unit_production",
]

PROFILE_NAMES = [*ARCHETYPE_PROFILE_NAMES, "generic"]

REQUIRED_ARCHETYPE_PROFILE_KEYS = {
    "name",
    "display_name",
    "description",
    "terminology",
    "critical_parameters",
    "sanity_ranges",
    "suggested_question_order",
    "defaults_hints",
    "routing",
}


def test_empty_business_schema_has_all_missing() -> None:
    schema = BusinessSchema.empty()

    assert schema.completeness() == 0.0


def test_parameter_confidence_validation() -> None:
    try:
        Parameter(confidence=1.5)
    except ValidationError:
        return

    raise AssertionError("Parameter(confidence=1.5) must raise ValidationError")


def test_business_schema_serializes_to_json() -> None:
    BusinessSchema.empty().model_dump_json()


def test_load_subscription_recurring_profile() -> None:
    profile = load_profile("subscription_recurring")

    assert profile["name"] == "subscription_recurring"


def test_load_all_archetype_profiles() -> None:
    for profile_name in PROFILE_NAMES:
        profile = load_profile(profile_name)

        assert profile["name"] == profile_name


def test_profiles_have_required_keys() -> None:
    for profile_name in PROFILE_NAMES:
        profile = load_profile(profile_name)

        assert REQUIRED_ARCHETYPE_PROFILE_KEYS <= profile.keys()


def test_archetype_profiles_have_routing_blocks() -> None:
    required_routing_keys = {
        "positive_signals",
        "negative_signals",
        "required_evidence",
        "insufficient_evidence_examples",
        "default_clarifying_question",
    }
    for profile_name in ARCHETYPE_PROFILE_NAMES:
        profile = load_profile(profile_name)

        assert required_routing_keys <= profile["routing"].keys()
        assert profile["routing"]["positive_signals"]
        assert profile["routing"]["negative_signals"]
        assert profile["routing"]["required_evidence"]
        assert profile["routing"]["default_clarifying_question"]


def test_load_generic_profile() -> None:
    load_profile("generic")
