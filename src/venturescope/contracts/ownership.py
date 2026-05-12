"""Actor/path ownership rules for BusinessDocument patches."""

from __future__ import annotations

from enum import Enum


class SchemaActor(str, Enum):
    ROUTER = "ROUTER"
    ACQUISITION = "ACQUISITION"
    CALCULATOR = "CALCULATOR"
    USER_EDIT = "USER_EDIT"
    SYSTEM = "SYSTEM"


PROTECTED_PATHS = {"schema_revision", "input_revision"}
PROFILE_PATHS = {"active_profile_name", "domain_profile_name"}
INPUT_ROOTS = ("core", "revenue_streams", "customer_dynamics")
COMPUTED_ROOT = "computed"


def is_protected_path(path: str) -> bool:
    return path in PROTECTED_PATHS


def is_profile_path(path: str) -> bool:
    return path in PROFILE_PATHS


def is_input_path(path: str) -> bool:
    return (
        path == "customer_dynamics"
        or path.startswith(tuple(f"{root}." for root in INPUT_ROOTS))
        or path.startswith("revenue_streams[")
    )


def is_computed_path(path: str) -> bool:
    return path == COMPUTED_ROOT or path.startswith(f"{COMPUTED_ROOT}.")


def affects_input_revision(path: str) -> bool:
    return is_input_path(path) or is_profile_path(path)


def actor_can_write(actor: SchemaActor, path: str) -> bool:
    if is_protected_path(path):
        return False
    if actor is SchemaActor.SYSTEM:
        return True
    if actor is SchemaActor.ROUTER:
        return is_profile_path(path)
    if actor in {SchemaActor.ACQUISITION, SchemaActor.USER_EDIT}:
        return is_input_path(path)
    if actor is SchemaActor.CALCULATOR:
        return is_computed_path(path)
    return False


__all__ = [
    "COMPUTED_ROOT",
    "INPUT_ROOTS",
    "PROFILE_PATHS",
    "PROTECTED_PATHS",
    "SchemaActor",
    "actor_can_write",
    "affects_input_revision",
    "is_computed_path",
    "is_input_path",
    "is_profile_path",
    "is_protected_path",
]
