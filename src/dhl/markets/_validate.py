"""Shared parameter validation for the price scenario generators.

Every simulator validates before creating its RNG, so impossible inputs
fail loudly with a ``ValueError`` naming the parameter instead of
silently producing NaN paths, empty arrays, or plausible paths with the
wrong dynamics, and seeded outputs for valid inputs stay bit-identical.

Each rule is stated as a finite bound: NaN slips past every plain
comparison (``nan < 0`` and ``nan > 0`` are both false), so finiteness
is checked explicitly rather than assumed.
"""

import math
import numbers


def validate_counts(n_paths, n_steps):
    """Return ``(n_paths, n_steps)`` as plain ints, or raise.

    Booleans and floats are rejected even when they hold a whole number:
    ``True`` paths or ``2.5`` steps are caller bugs, not scenarios.
    """
    checked = []
    for name, value in (("n_paths", n_paths), ("n_steps", n_steps)):
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Integral)
            or value <= 0
        ):
            raise ValueError(
                f"{name} must be a positive integer, got {value!r}")
        checked.append(int(value))
    return tuple(checked)


def _finite_value(name, value):
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def check_finite(name, value):
    """Require a finite real number (either sign is legitimate)."""
    _finite_value(name, value)


def check_positive(name, value):
    """Require a finite real number strictly above zero."""
    _finite_value(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")


def check_nonnegative(name, value):
    """Require a finite real number at or above zero."""
    _finite_value(name, value)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative, got {value!r}")


def check_correlation(name, value):
    """Require a finite correlation in [-1, 1]; the endpoints are valid."""
    _finite_value(name, value)
    if value < -1.0 or value > 1.0:
        raise ValueError(f"{name} must be in [-1, 1], got {value!r}")


def validate_positive_int(name, value):
    """Return ``value`` as a plain positive int, or raise naming it."""
    if (isinstance(value, bool)
            or not isinstance(value, numbers.Integral)
            or value <= 0):
        raise ValueError(
            f"{name} must be a positive integer, got {value!r}")
    return int(value)
