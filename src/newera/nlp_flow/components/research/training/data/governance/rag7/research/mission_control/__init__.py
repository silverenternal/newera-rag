"""Deterministic, proof-carrying routing for governed model-change missions."""

from .controller import (
    MISSION_SCHEMA_VERSION,
    compile_mission_action,
    verify_action_certificate,
)

__all__ = ["MISSION_SCHEMA_VERSION", "compile_mission_action", "verify_action_certificate"]
