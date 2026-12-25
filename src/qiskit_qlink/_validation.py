"""Lightweight scalar validation helpers for qiskit_qlink."""

from __future__ import annotations

import math
from typing import Any


def require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    return normalized


def require_positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return value


def require_non_negative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be greater than or equal to 0")
    return value


def require_finite_number(name: str, value: Any) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def require_positive_number(name: str, value: Any) -> float:
    normalized = require_finite_number(name, value)
    if normalized <= 0.0:
        raise ValueError(f"{name} must be greater than 0")
    return normalized


def require_non_negative_number(name: str, value: Any) -> float:
    normalized = require_finite_number(name, value)
    if normalized < 0.0:
        raise ValueError(f"{name} must be greater than or equal to 0")
    return normalized


def require_probability(name: str, value: Any) -> float:
    normalized = require_finite_number(name, value)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return normalized


def require_optional_probability(name: str, value: Any) -> float | None:
    if value is None:
        return None
    return require_probability(name, value)


def require_choice(name: str, value: Any, choices: set[str] | frozenset[str]) -> str:
    normalized = require_non_empty_str(name, value)
    if normalized not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"{name} must be one of: {allowed}")
    return normalized
