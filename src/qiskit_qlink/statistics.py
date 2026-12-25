"""Statistical confidence intervals and Bell-CHSH Delta-method uncertainty."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

DEFAULT_CONFIDENCE_LEVEL = 0.95


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Serializable confidence interval preserving ``None`` when undefined."""

    level: float
    method: str
    n: int
    bounds: tuple[float | None, float | None]

    def __post_init__(self) -> None:
        _validate_level(self.level)
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("confidence interval method must be a non-empty string")
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 0:
            raise ValueError("confidence interval n must be a non-negative integer")
        if (
            not isinstance(self.bounds, tuple)
            or len(self.bounds) != 2
            or any(
                bound is not None
                and (
                    isinstance(bound, bool)
                    or not isinstance(bound, int | float)
                    or not math.isfinite(float(bound))
                )
                for bound in self.bounds
            )
        ):
            raise ValueError(
                "confidence interval bounds must be finite numbers or None",
            )
        if (self.bounds[0] is None) != (self.bounds[1] is None):
            raise ValueError(
                "confidence interval bounds must be both defined or undefined",
            )
        if self.bounds[0] is not None and self.bounds[0] > self.bounds[1]:
            raise ValueError(
                "confidence interval lower bound must not exceed upper bound",
            )

    @property
    def lower(self) -> float | None:
        return self.bounds[0]

    @property
    def upper(self) -> float | None:
        return self.bounds[1]

    @property
    def defined(self) -> bool:
        return self.lower is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "method": self.method,
            "n": self.n,
            "bounds": [self.lower, self.upper],
        }


def wilson_interval(
    successes: int,
    trials: int,
    *,
    level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> ConfidenceInterval:
    """Return a Wilson score interval for ``successes / trials``."""

    _validate_level(level)
    _validate_count("successes", successes)
    _validate_count("trials", trials)
    if successes > trials:
        raise ValueError("successes must not exceed trials")
    if trials == 0:
        return ConfidenceInterval(level, "wilson", 0, (None, None))

    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    proportion = successes / trials
    z_squared = z * z
    denominator = 1.0 + z_squared / trials
    centre = (proportion + z_squared / (2.0 * trials)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z_squared / (4.0 * trials * trials),
        )
        / denominator
    )
    return ConfidenceInterval(
        level,
        "wilson",
        trials,
        (max(0.0, centre - half_width), min(1.0, centre + half_width)),
    )


def t_interval(
    values: Iterable[int | float],
    *,
    level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> ConfidenceInterval:
    """Return a two-sided Student *t* interval for independent repeat means."""

    _validate_level(level)
    observations = [float(value) for value in values]
    if any(not math.isfinite(value) for value in observations):
        raise ValueError("confidence interval values must be finite")
    n = len(observations)
    if n < 2:
        return ConfidenceInterval(level, "t", n, (None, None))
    mean = math.fsum(observations) / n
    variance = math.fsum((value - mean) ** 2 for value in observations) / (n - 1)
    standard_error = math.sqrt(variance / n)
    critical = _student_t_critical(level, n - 1)
    half_width = critical * standard_error
    return ConfidenceInterval(level, "t", n, (mean - half_width, mean + half_width))


def chsh_statistical_summary(
    setting_rows: Sequence[Mapping[str, Any]],
    chsh_s: float | None,
    *,
    classical_bound: float = 2.0,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> dict[str, Any]:
    """Compute analytical Delta-method SE, CI, and p-value for Bell-CHSH ``S``.

    For four CHSH analyzer settings with coincidence counts ``N_ij`` and
    correlations ``E_ij``, the analytical binomial Delta-method standard error
    is ``SE(S) = sqrt(sum_{(i,j)} max(0, 1 - E_ij^2) / N_ij)``.
    """

    _validate_level(confidence_level)
    if (
        isinstance(classical_bound, bool)
        or not isinstance(classical_bound, int | float)
        or not math.isfinite(float(classical_bound))
    ):
        raise ValueError("classical_bound must be a finite number")

    conf = float(confidence_level)
    bound = float(classical_bound)
    chsh_rows = [
        row
        for row in setting_rows
        if isinstance(row, Mapping) and row.get("used_for_chsh") is True
    ]

    parsed_terms: list[tuple[int, float]] = []
    total_n = 0
    for row in chsh_rows:
        raw_n = row.get("coincidences")
        if raw_n is None:
            same = row.get("same")
            diff = row.get("different")
            if (
                isinstance(same, int)
                and not isinstance(same, bool)
                and isinstance(diff, int)
                and not isinstance(diff, bool)
            ):
                raw_n = same + diff
        if not isinstance(raw_n, int) or isinstance(raw_n, bool) or raw_n < 0:
            continue
        total_n += raw_n
        raw_corr = row.get("correlation")
        if raw_corr is None and raw_n > 0:
            same = row.get("same")
            diff = row.get("different")
            if (
                isinstance(same, int)
                and not isinstance(same, bool)
                and isinstance(diff, int)
                and not isinstance(diff, bool)
            ):
                raw_corr = (same - diff) / raw_n
        if (
            raw_n > 0
            and isinstance(raw_corr, int | float)
            and not isinstance(raw_corr, bool)
            and math.isfinite(float(raw_corr))
        ):
            parsed_terms.append((raw_n, float(raw_corr)))

    valid_s = (
        chsh_s is not None
        and not isinstance(chsh_s, bool)
        and isinstance(chsh_s, int | float)
        and math.isfinite(float(chsh_s))
    )
    if len(parsed_terms) != 4 or not valid_s:
        return {
            "chsh_s": float(chsh_s) if valid_s else None,
            "classical_bound": bound,
            "confidence_level": conf,
            "chsh_term_count": len(parsed_terms),
            "chsh_sample_size": total_n,
            "standard_error": None,
            "confidence_interval": (None, None),
            "z_score_above_classical": None,
            "p_value_local_realism": None,
            "statistically_significant_violation": None,
            "method": "delta_method_normal",
        }

    s_val = float(chsh_s)
    variance = sum(max(0.0, 1.0 - corr * corr) / n_ij for n_ij, corr in parsed_terms)
    standard_error = math.sqrt(variance)
    z_critical = NormalDist().inv_cdf(0.5 + conf / 2.0)
    ci_low = s_val - z_critical * standard_error
    ci_high = s_val + z_critical * standard_error

    if standard_error > 0.0:
        z_score = (s_val - bound) / standard_error
        p_value = 0.5 * math.erfc(z_score / math.sqrt(2.0))
        significant = bool(ci_low > bound)
    elif s_val > bound:
        z_score = math.inf
        p_value = 0.0
        significant = True
    elif s_val < bound:
        z_score = -math.inf
        p_value = 1.0
        significant = False
    else:
        z_score = 0.0
        p_value = 0.5
        significant = False

    return {
        "chsh_s": s_val,
        "classical_bound": bound,
        "confidence_level": conf,
        "chsh_term_count": len(parsed_terms),
        "chsh_sample_size": total_n,
        "standard_error": standard_error,
        "confidence_interval": (ci_low, ci_high),
        "z_score_above_classical": z_score,
        "p_value_local_realism": p_value,
        "statistically_significant_violation": significant,
        "method": "delta_method_normal",
    }


def _validate_level(level: float) -> None:
    if (
        isinstance(level, bool)
        or not isinstance(level, int | float)
        or not math.isfinite(float(level))
        or not 0.0 < float(level) < 1.0
    ):
        raise ValueError("confidence level must be finite and strictly between 0 and 1")


def _validate_count(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _student_t_critical(level: float, degrees_of_freedom: int) -> float:
    target = 0.5 + level / 2.0
    lower = 0.0
    upper = 1.0
    while _student_t_cdf(upper, degrees_of_freedom) < target:
        upper *= 2.0
    for _ in range(90):
        middle = (lower + upper) / 2.0
        if _student_t_cdf(middle, degrees_of_freedom) < target:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2.0


def _student_t_cdf(value: float, degrees_of_freedom: int) -> float:
    if value == 0.0:
        return 0.5
    x = degrees_of_freedom / (degrees_of_freedom + value * value)
    tail = 0.5 * _regularized_beta(x, degrees_of_freedom / 2.0, 0.5)
    return 1.0 - tail if value > 0.0 else tail


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_factor = (
        a * math.log(x)
        + b * math.log1p(-x)
        - math.lgamma(a)
        - math.lgamma(b)
        + math.lgamma(a + b)
    )
    factor = math.exp(log_factor)
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_continued_fraction(a, b, x) / a
    return 1.0 - factor * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    epsilon = 3e-14
    maximum_iterations = 200
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    result = d
    for iteration in range(1, maximum_iterations + 1):
        doubled = 2.0 * iteration
        numerator = iteration * (b - iteration) * x
        denominator = (qam + doubled) * (a + doubled)
        delta = numerator / denominator
        d = 1.0 + delta * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + delta / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        result *= d * c
        numerator = -(a + iteration) * (qab + iteration) * x
        denominator = (a + doubled) * (qap + doubled)
        delta = numerator / denominator
        d = 1.0 + delta * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + delta / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        correction = d * c
        result *= correction
        if abs(correction - 1.0) < epsilon:
            break
    return result
