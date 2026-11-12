"""Statistical Non-Superiority (TOST), pLDDT Confound & Powered Discovery Floor Audit.

Implements the statistical audit methodology of the companion *Proteus* study
(Zenodo DOI: ``10.5281/zenodo.20758580``):
- ``run_tost_non_superiority``: Two One-Sided Tests (TOST) equivalence and
  one-sided non-superiority evaluation across sequence-identity strata
  (``>= 30%`` near-homologs vs. ``< 20%`` dark tail) against random triad-bearing
  or sequence-homology baselines within pre-registered margin ``delta``.
- ``evaluate_plddt_confound_and_powered_floor``: Fold-confidence (``pLDDT``)
  Mann-Whitney U / KS / Cliff's delta stratification, deterministic ``PCG64``
  histogram-matched ``pLDDT`` re-screening (seed ``1729``), bits-per-residue
  information gradient, and minimum powered discovery sample-size floors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from math import comb
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import ks_2samp, mannwhitneyu, norm, spearmanr

from .controls import DEFAULT_PROTEUS_SEED, PINNED_COMPOSITE_THRESHOLD
from .geometry import make_pcg64_rng


def _std_normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def wilson_ci(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score ``(1 - alpha)`` confidence interval for binomial proportion ``k / n``."""
    if n <= 0:
        return (0.0, 0.0)
    z = float(norm.ppf(1.0 - 0.5 * alpha))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_interval(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson ``(1 - alpha)`` binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(0.5 * alpha, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1.0 - 0.5 * alpha, k + 1, n - k))
    return (lo, hi)


def clopper_pearson_one_sided_upper(k: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact one-sided ``(1 - alpha)`` Clopper-Pearson upper bound (e.g. ``1 - alpha^(1/n)`` at ``k=0``)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Exact two-sided Fisher hypergeometric p-value for a 2x2 table."""
    a, b = int(k1), int(n1 - k1)
    c, d = int(k2), int(n2 - k2)
    r1, r2 = a + b, c + d
    c1 = a + c
    tot = r1 + r2
    if tot == 0:
        return 1.0

    def _pmf(x: int) -> float:
        return (comb(r1, x) * comb(r2, c1 - x)) / comb(tot, c1)

    p_obs = _pmf(a)
    lo = max(0, c1 - r2)
    hi = min(c1, r1)
    p_val = sum(_pmf(x) for x in range(lo, hi + 1) if _pmf(x) <= p_obs * (1.0 + 1e-9))
    return min(1.0, float(p_val))


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Pooled two-proportion z-statistic and two-sided p-value."""
    if n1 <= 0 or n2 <= 0:
        return (float("nan"), 1.0)
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 0.0))
    if se <= 1e-15:
        return (0.0 if abs(p1 - p2) <= 1e-15 else math.copysign(math.inf, p1 - p2), 1.0 if abs(p1 - p2) <= 1e-15 else 0.0)
    z = (p1 - p2) / se
    return (float(z), float(math.erfc(abs(z) / math.sqrt(2.0))))


@dataclass(frozen=True)
class TOSTAuditResult:
    """Result of Two One-Sided Tests (TOST) equivalence & non-superiority evaluation."""

    k_candidate: int
    n_candidate: int
    rate_candidate: float
    wilson95_candidate: tuple[float, float]
    k_baseline: int
    n_baseline: int
    rate_baseline: float
    wilson95_baseline: tuple[float, float]
    difference: float
    se_unpooled: float
    delta: float
    alpha: float
    z_upper: float
    p_upper_non_superiority: float
    z_lower: float
    p_lower_non_inferiority: float
    ci90_difference: tuple[float, float]
    one_sided_95_upper_bound: float
    equivalent_within_delta: bool
    non_superior_established: bool
    depleted_below_delta: bool
    two_proportion_z: float
    two_proportion_p: float
    fisher_p: float
    verdict: str
    strata_results: dict[str, dict[str, Any]] | None = None


def run_tost_non_superiority(
    k_candidate: int,
    n_candidate: int,
    k_baseline: int,
    n_baseline: int,
    *,
    delta: float = 0.10,
    alpha: float = 0.05,
    strata: Mapping[str, tuple[int, int]] | None = None,
) -> TOSTAuditResult:
    """Evaluate TOST equivalence and one-sided non-superiority of structure-first
    filtering (``k_candidate / n_candidate``) against a baseline (``k_baseline / n_baseline``).

    Tests on ``d = p_candidate - p_baseline`` at pre-registered margin ``delta`` (default ``0.10``):
    - **Non-superiority** (``H0: d >= +delta``): rejected when ``p_upper < alpha``,
      establishing that the candidate screen is NOT enriched above baseline by ``>= delta``.
    - **Non-inferiority** (``H0: d <= -delta``): rejected when ``p_lower < alpha``.
    - **Two-sided TOST equivalence**: holds iff both ``p_upper < alpha`` and ``p_lower < alpha``
      (equivalently, the ``(1 - 2*alpha)`` confidence interval lies strictly inside ``(-delta, +delta)``).

    If ``strata`` (e.g. ``{"near_homologs_ge30": (18, 24), "dark_tail_lt20": (0, 22)}``)
    is supplied, each sequence-identity stratum is simultaneously audited against the
    same baseline.
    """
    if n_candidate <= 0 or n_baseline <= 0:
        raise ValueError("n_candidate and n_baseline must both be positive integers.")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1).")
    if not (0.0 < alpha < 0.5):
        raise ValueError("alpha must lie in (0, 0.5).")

    p1 = k_candidate / n_candidate
    p2 = k_baseline / n_baseline
    diff = p1 - p2

    # Unpooled Wald standard error with Haldane-style boundary floor when p=0 or p=1
    v1 = p1 * (1.0 - p1) / n_candidate
    v2 = p2 * (1.0 - p2) / n_baseline
    if v1 + v2 <= 1e-15:
        p_adj = (k_candidate + 0.5) / (n_candidate + 1.0)
        q_adj = (k_baseline + 0.5) / (n_baseline + 1.0)
        se = math.sqrt(p_adj * (1.0 - p_adj) / n_candidate + q_adj * (1.0 - q_adj) / n_baseline)
    else:
        se = math.sqrt(v1 + v2)

    z_alpha = float(norm.ppf(1.0 - alpha))  # 1.6448536 for alpha=0.05 (90% two-sided CI)
    z_upper = (diff - delta) / se
    p_upper = _std_normal_cdf(z_upper)
    z_lower = (diff + delta) / se
    p_lower = 1.0 - _std_normal_cdf(z_lower)

    ci90 = (diff - z_alpha * se, diff + z_alpha * se)
    upper_95 = diff + z_alpha * se

    equivalent = bool((p_upper < alpha) and (p_lower < alpha))
    non_superior = bool(p_upper < alpha and upper_95 < delta)
    depleted = bool(non_superior and ci90[1] < -delta)

    z2, z2p = two_proportion_z_test(k_candidate, n_candidate, k_baseline, n_baseline)
    fish_p = fisher_exact_two_sided(k_candidate, n_candidate, k_baseline, n_baseline)

    delta_pp = 100.0 * delta
    if equivalent:
        verdict = (
            f"EQUIVALENT within +/-{delta_pp:.1f} pp: 90% CI "
            f"({100.0 * ci90[0]:+.1f}, {100.0 * ci90[1]:+.1f}) pp lies inside (-{delta_pp:.1f}, +{delta_pp:.1f})."
        )
    elif depleted:
        verdict = (
            f"NON-SUPERIORITY established & DEPLETED below baseline by >{delta_pp:.1f} pp "
            f"(p_upper={p_upper:.3g}, 95% upper bound {100.0 * upper_95:+.1f} pp)."
        )
    elif non_superior:
        verdict = (
            f"NON-SUPERIORITY established within +{delta_pp:.1f} pp "
            f"(p_upper={p_upper:.3g}, 95% upper bound {100.0 * upper_95:+.1f} pp)."
        )
    elif diff > 0.0 and z2p < alpha:
        verdict = (
            f"ENRICHED above baseline ({100.0 * diff:+.1f} pp, two-prop p={z2p:.3g}, "
            f"95% upper bound {100.0 * upper_95:+.1f} pp)."
        )
    else:
        verdict = (
            f"INCONCLUSIVE at delta={delta_pp:.1f} pp (p_upper={p_upper:.3g}, "
            f"90% CI {100.0 * ci90[0]:+.1f} to {100.0 * ci90[1]:+.1f} pp)."
        )

    strata_out: dict[str, dict[str, Any]] | None = None
    if strata is not None:
        strata_out = {}
        for label, (ks, ns) in strata.items():
            sub = run_tost_non_superiority(
                ks, ns, k_baseline, n_baseline, delta=delta, alpha=alpha, strata=None
            )
            strata_out[label] = {
                "k": sub.k_candidate,
                "n": sub.n_candidate,
                "rate": sub.rate_candidate,
                "wilson95": list(sub.wilson95_candidate),
                "clopper_pearson_95_upper": clopper_pearson_one_sided_upper(ks, ns, alpha=alpha),
                "difference": sub.difference,
                "ci90_difference": list(sub.ci90_difference),
                "p_upper_non_superiority": sub.p_upper_non_superiority,
                "non_superior_established": sub.non_superior_established,
                "equivalent_within_delta": sub.equivalent_within_delta,
                "depleted_below_delta": sub.depleted_below_delta,
                "fisher_p": sub.fisher_p,
                "verdict": sub.verdict,
            }

    return TOSTAuditResult(
        k_candidate=int(k_candidate),
        n_candidate=int(n_candidate),
        rate_candidate=float(p1),
        wilson95_candidate=wilson_ci(k_candidate, n_candidate, alpha=alpha),
        k_baseline=int(k_baseline),
        n_baseline=int(n_baseline),
        rate_baseline=float(p2),
        wilson95_baseline=wilson_ci(k_baseline, n_baseline, alpha=alpha),
        difference=float(diff),
        se_unpooled=float(se),
        delta=float(delta),
        alpha=float(alpha),
        z_upper=float(z_upper),
        p_upper_non_superiority=float(p_upper),
        z_lower=float(z_lower),
        p_lower_non_inferiority=float(p_lower),
        ci90_difference=ci90,
        one_sided_95_upper_bound=float(upper_95),
        equivalent_within_delta=equivalent,
        non_superior_established=non_superior,
        depleted_below_delta=depleted,
        two_proportion_z=z2,
        two_proportion_p=z2p,
        fisher_p=fish_p,
        verdict=verdict,
        strata_results=strata_out,
    )


def cliffs_delta(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Rank-biserial Cliff's delta effect size ``2U / (n*m) - 1`` in ``[-1, +1]``."""
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    u_stat, _ = mannwhitneyu(a, b, alternative="two-sided")
    return float(2.0 * u_stat / (len(a) * len(b)) - 1.0)


def min_powered_sample_size(
    baseline_rate: float = 0.5024,
    *,
    delta: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.80,
    allocation_ratio: float = 1.0,
) -> int:
    """Minimum candidate sample size ``n_cand`` required to achieve ``power`` for a
    one-sided non-superiority test at margin ``delta`` when true rates equal ``baseline_rate``.

    With baseline size ``n_base = allocation_ratio * n_cand``:
        n_cand >= ((z_{1-alpha} + z_{power})^2 * p*(1 - p) * (1 + 1/allocation_ratio)) / delta^2
    """
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must lie in (0, 1).")
    z_a = float(norm.ppf(1.0 - alpha))
    z_b = float(norm.ppf(power))
    var_factor = baseline_rate * (1.0 - baseline_rate) * (1.0 + 1.0 / max(allocation_ratio, 1e-6))
    n_req = ((z_a + z_b) ** 2) * var_factor / (delta * delta)
    return int(math.ceil(n_req))


@dataclass(frozen=True)
class ConfoundAndFloorAudit:
    """Comprehensive pLDDT confound, bits-gradient, and powered discovery floor audit."""

    pinned_threshold: float
    seed: int
    plddt_divergent_vs_baseline: dict[str, float | int]
    plddt_divergent_vs_homolog: dict[str, float | int]
    matched_plddt_rescreen: dict[str, Any]
    bits_per_residue_gradient: dict[str, Any]
    powered_discovery_floor: dict[str, Any]


def evaluate_plddt_confound_and_powered_floor(
    divergent_records: Sequence[Mapping[str, Any]],
    baseline_records: Sequence[Mapping[str, Any]],
    homolog_records: Sequence[Mapping[str, Any]] | None = None,
    *,
    delta: float = 0.10,
    alpha: float = 0.05,
    seed: int = DEFAULT_PROTEUS_SEED,
) -> ConfoundAndFloorAudit:
    """Quantify fold-confidence (``pLDDT``) stratification, bits-per-residue
    information gradient, and minimum powered discovery floors.

    Each record mapping is expected to provide:
    - ``plddt``: float in ``[0, 1]`` (or ``[0, 100]``, auto-normalized)
    - ``passes_cleft``: bool (whether composite score >= ``-1.1587``)
    - ``composite_score``: optional float
    - ``bits_per_residue`` (or ``foldseek_bits`` and ``n_residues``): optional float
    """
    def _norm_p(val: float) -> float:
        return val / 100.0 if val > 1.5 else val

    div_p = np.asarray([_norm_p(float(r["plddt"])) for r in divergent_records], dtype=np.float64)
    div_pass = np.asarray([bool(r["passes_cleft"]) for r in divergent_records], dtype=bool)
    base_p = np.asarray([_norm_p(float(r["plddt"])) for r in baseline_records], dtype=np.float64)
    base_pass = np.asarray([bool(r["passes_cleft"]) for r in baseline_records], dtype=bool)

    if len(div_p) == 0 or len(base_p) == 0:
        raise ValueError("divergent_records and baseline_records must both be non-empty.")

    _, mwu_db = mannwhitneyu(div_p, base_p, alternative="two-sided")
    _, ks_db = ks_2samp(div_p, base_p)
    cd_db = cliffs_delta(div_p, base_p)

    plddt_db = {
        "n_divergent": int(len(div_p)),
        "n_baseline": int(len(base_p)),
        "median_divergent": float(np.median(div_p)),
        "median_baseline": float(np.median(base_p)),
        "mannwhitney_p": float(mwu_db),
        "ks_p": float(ks_db),
        "cliffs_delta": float(cd_db),
    }

    if homolog_records:
        hom_p = np.asarray([_norm_p(float(r["plddt"])) for r in homolog_records], dtype=np.float64)
        _, mwu_dh = mannwhitneyu(div_p, hom_p, alternative="two-sided")
        _, ks_dh = ks_2samp(div_p, hom_p)
        cd_dh = cliffs_delta(div_p, hom_p)
        plddt_dh: dict[str, float | int] = {
            "n_divergent": int(len(div_p)),
            "n_homolog": int(len(hom_p)),
            "median_divergent": float(np.median(div_p)),
            "median_homolog": float(np.median(hom_p)),
            "mannwhitney_p": float(mwu_dh),
            "ks_p": float(ks_dh),
            "cliffs_delta": float(cd_dh),
        }
    else:
        plddt_dh = {"n_divergent": int(len(div_p)), "n_homolog": 0}

    # Seed-1729 PCG64 histogram-matched pLDDT re-screen on [0.70, 1.00]
    rng = make_pcg64_rng(seed)
    bins = np.linspace(0.70, 1.00, 7)
    base_hist, _ = np.histogram(np.clip(base_p, 0.70, 0.9999), bins=bins)
    base_frac = base_hist / max(int(np.sum(base_hist)), 1)
    div_bins = np.clip(np.digitize(div_p, bins) - 1, 0, len(bins) - 2)

    caps: list[float] = []
    for b_idx in range(len(bins) - 1):
        avail = int(np.sum(div_bins == b_idx))
        if base_frac[b_idx] > 0:
            caps.append(avail / base_frac[b_idx])
    target_n = int(min(caps)) if caps else 0

    matched_indices: list[int] = []
    if target_n >= 4:
        for b_idx in range(len(bins) - 1):
            take = int(round(target_n * float(base_frac[b_idx])))
            pool = np.nonzero(div_bins == b_idx)[0]
            if take > 0 and len(pool) > 0:
                chosen = rng.choice(pool, size=min(take, len(pool)), replace=False)
                matched_indices.extend(int(i) for i in chosen)
    else:
        # Nearest-neighbor quantile matching fallback for compact ensembles
        for bp in base_p[: min(len(base_p), len(div_p))]:
            order = np.argsort(np.abs(div_p - bp))
            for cand_i in order:
                if int(cand_i) not in matched_indices:
                    matched_indices.append(int(cand_i))
                    break

    matched_idx_arr = np.asarray(matched_indices, dtype=np.int64)
    unmatched_rate = float(np.mean(div_pass))
    baseline_rate = float(np.mean(base_pass))
    matched_k = int(np.sum(div_pass[matched_idx_arr])) if len(matched_idx_arr) > 0 else 0
    matched_n = int(len(matched_idx_arr))
    matched_rate = matched_k / matched_n if matched_n > 0 else float("nan")

    matched_rescreen = {
        "n_matched": matched_n,
        "k_matched_above_line": matched_k,
        "matched_rate": matched_rate,
        "unmatched_divergent_rate": unmatched_rate,
        "baseline_rate": baseline_rate,
        "depletion_persists_after_plddt_matching": bool(
            matched_n > 0 and matched_rate < (baseline_rate - 0.5 * delta)
        ),
    }

    # Bits-per-residue information gradient across combined cohort records
    combined: list[Mapping[str, Any]] = list(divergent_records) + list(baseline_records)
    if homolog_records:
        combined.extend(homolog_records)

    bpr_vals: list[float] = []
    comp_vals: list[float] = []
    pass_vals: list[int] = []
    for rec in combined:
        if "bits_per_residue" in rec and rec["bits_per_residue"] is not None:
            bpr = float(rec["bits_per_residue"])
        elif "foldseek_bits" in rec and rec["foldseek_bits"] is not None:
            n_res = float(rec.get("n_residues", 260.0))
            bpr = float(rec["foldseek_bits"]) / max(n_res, 1.0)
        else:
            continue
        bpr_vals.append(bpr)
        pass_vals.append(1 if rec["passes_cleft"] else 0)
        if "composite_score" in rec and rec["composite_score"] is not None:
            comp_vals.append(float(rec["composite_score"]))

    bpr_arr = np.asarray(bpr_vals, dtype=np.float64)
    pass_arr = np.asarray(pass_vals, dtype=np.int64)
    if len(bpr_arr) >= 4 and np.std(bpr_arr) > 1e-12:
        target_y = np.asarray(comp_vals, dtype=np.float64) if len(comp_vals) == len(bpr_arr) else pass_arr
        rho_bpr, p_bpr = spearmanr(bpr_arr, target_y)
        low_mask = bpr_arr < float(np.median(bpr_arr))
        high_mask = ~low_mask
        low_rate = float(np.mean(pass_arr[low_mask])) if np.any(low_mask) else 0.0
        high_rate = float(np.mean(pass_arr[high_mask])) if np.any(high_mask) else 0.0
    else:
        rho_bpr, p_bpr = 0.0, 1.0
        low_rate, high_rate = 0.0, 0.0

    bits_gradient = {
        "n_evaluated": int(len(bpr_arr)),
        "spearman_rho_bits_per_res": float(rho_bpr),
        "spearman_p": float(p_bpr),
        "high_bits_tier_pass_rate": high_rate,
        "low_bits_tier_pass_rate": low_rate,
        "rate_drop_high_to_low": high_rate - low_rate,
    }

    # Minimum powered discovery floor analysis
    p_base_safe = min(max(baseline_rate, 0.05), 0.95)
    n_min_80 = min_powered_sample_size(p_base_safe, delta=delta, alpha=alpha, power=0.80)
    n_min_90 = min_powered_sample_size(p_base_safe, delta=delta, alpha=alpha, power=0.90)
    k_div = int(np.sum(div_pass))
    n_div = int(len(div_pass))
    cp_upper_95 = clopper_pearson_one_sided_upper(k_div, n_div, alpha=alpha)

    powered_floor = {
        "baseline_floor_rate": baseline_rate,
        "delta": float(delta),
        "alpha": float(alpha),
        "min_n_power_80": n_min_80,
        "min_n_power_90": n_min_90,
        "divergent_k": k_div,
        "divergent_n": n_div,
        "divergent_one_sided_95_upper_rate": cp_upper_95,
        "cohort_meets_80pct_power_floor": bool(n_div >= n_min_80),
    }

    return ConfoundAndFloorAudit(
        pinned_threshold=PINNED_COMPOSITE_THRESHOLD,
        seed=int(seed),
        plddt_divergent_vs_baseline=plddt_db,
        plddt_divergent_vs_homolog=plddt_dh,
        matched_plddt_rescreen=matched_rescreen,
        bits_per_residue_gradient=bits_gradient,
        powered_discovery_floor=powered_floor,
    )


# --------------------------------------------------------------------------- #
# Standardized AveryCorp Ecosystem Diagnostic Contract (AuditReport)
# --------------------------------------------------------------------------- #
import json  # noqa: E402
from typing import Literal  # noqa: E402

SUITE_I_NAME: Literal["Suite I: Clinical Quantitative-MRI Trust Spine"] = (
    "Suite I: Clinical Quantitative-MRI Trust Spine"
)
SUITE_II_NAME: Literal["Suite II: Scientific Identifiability & Null-Audit Suite"] = (
    "Suite II: Scientific Identifiability & Null-Audit Suite"
)
SuiteLiteral = Literal[
    "Suite I: Clinical Quantitative-MRI Trust Spine",
    "Suite II: Scientific Identifiability & Null-Audit Suite",
]
StatusLiteral = Literal["PASS", "WARN", "HALT"]


def _to_builtin(val: Any) -> float | int | str | bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    return str(val)


@dataclass(frozen=True)
class AuditReport:
    """Standardized AveryCorp scientific identifiability and diagnostic audit report."""

    package: str
    version: str
    suite: SuiteLiteral
    stage_role: str
    status: StatusLiteral
    verdict: str
    metrics: dict[str, float | int | str | bool]
    thresholds: dict[str, float | int | str]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report to a JSON-compatible Python dictionary."""
        return {
            "package": str(self.package),
            "version": str(self.version),
            "suite": str(self.suite),
            "stage_role": str(self.stage_role),
            "status": str(self.status),
            "verdict": str(self.verdict),
            "metrics": {str(k): _to_builtin(v) for k, v in self.metrics.items()},
            "thresholds": {str(k): _to_builtin(v) for k, v in self.thresholds.items()},
            "seed": int(self.seed),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the audit report to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def summary_line(self) -> str:
        """Return a concise one-line human-readable status summary."""
        return (
            f"[{self.status}] {self.package} v{self.version} "
            f"({self.suite} | {self.stage_role}) -> {self.verdict}"
        )


def run_audit(
    seed: int = 42,
    *,
    delta: float = 0.10,
    alpha: float = 0.05,
    threshold: float = PINNED_COMPOSITE_THRESHOLD,
) -> AuditReport:
    """Run the Suite II SHA-256 control, pLDDT stratification, and TOST non-superiority audit."""
    from . import __version__
    from .controls import verify_controls_manifest
    from .geometry import (
        generate_synthetic_hydrolase_ensemble,
        score_catalytic_triad,
        score_cleft_exposure,
    )

    manifest_check = verify_controls_manifest()
    controls_valid = bool(manifest_check["valid"])
    ensemble = generate_synthetic_hydrolase_ensemble(seed=int(seed))

    def _screen_models(models: Sequence[Any]) -> dict[str, Any]:
        s4_pass = 0
        s5_pass = 0
        recs: list[dict[str, Any]] = []
        for m in models:
            triad = score_catalytic_triad(m)
            if triad.passes and triad.ser_res_id is not None:
                s4_pass += 1
                cleft = score_cleft_exposure(
                    m, triad.ser_res_id, chain_id=triad.chain_id, threshold=threshold
                )
                if cleft.passes_cleft_gate:
                    s5_pass += 1
                n_ca = int((m.atom_name == "CA").sum()) or 84
                recs.append(
                    {
                        "plddt": m.mean_plddt,
                        "passes_cleft": cleft.passes_cleft_gate,
                        "composite_score": cleft.composite_score,
                        "foldseek_bits": m.foldseek_bits or 0.0,
                        "n_residues": n_ca,
                        "bits_per_residue": (m.foldseek_bits or 0.0) / n_ca,
                    }
                )
        return {
            "n_total": len(models),
            "n_s4": s4_pass,
            "n_s5": s5_pass,
            "rate": (s5_pass / s4_pass) if s4_pass > 0 else 0.0,
            "records": recs,
        }

    pos = _screen_models(ensemble["positive_controls"])
    neg = _screen_models(ensemble["negative_controls"])
    traps = _screen_models(ensemble["inactivated_traps"])
    hom = _screen_models(ensemble["near_homologs_ge30"])
    dark = _screen_models(ensemble["dark_tail_lt20"])
    floor = _screen_models(ensemble["random_floor"])

    pooled_k = int(hom["n_s5"] + dark["n_s5"])
    pooled_n = int(hom["n_s4"] + dark["n_s4"])
    tost = run_tost_non_superiority(
        pooled_k,
        pooled_n,
        int(floor["n_s5"]),
        int(floor["n_s4"]),
        delta=float(delta),
        alpha=float(alpha),
        strata={
            "near_homologs_ge30": (int(hom["n_s5"]), int(hom["n_s4"])),
            "dark_tail_lt20": (int(dark["n_s5"]), int(dark["n_s4"])),
        },
    )
    confound = evaluate_plddt_confound_and_powered_floor(
        dark["records"],
        floor["records"],
        hom["records"],
        delta=float(delta),
        alpha=float(alpha),
        seed=int(seed),
    )

    dark_tost_p = float(
        tost.strata_results["dark_tail_lt20"]["p_upper_non_superiority"]
        if tost.strata_results and "dark_tail_lt20" in tost.strata_results
        else tost.p_upper_non_superiority
    )
    pos_neg_ok = (pos["rate"] >= 0.85) and (neg["rate"] <= 0.15) and (traps["n_s4"] == 0)
    tost_ok = bool(tost.non_superior_established) and (dark_tost_p <= float(alpha))

    if controls_valid and pos_neg_ok and tost_ok:
        status: StatusLiteral = "PASS"
        verdict = (
            f"TOST_NON_SUPERIORITY_CONFIRMED: SHA-256 controls locked ({manifest_check['total_structures']}), "
            f"positive recall = {pos['rate']:.2f}, pooled TOST non-superiority p = "
            f"{tost.p_upper_non_superiority:.3e} (dark-tail p = {dark_tost_p:.3e})."
        )
    elif controls_valid and pos_neg_ok:
        status = "WARN"
        verdict = (
            f"TOST_INCONCLUSIVE: Controls valid, but pooled non-superiority p = "
            f"{tost.p_upper_non_superiority:.4f} exceeds alpha = {alpha:.2f}."
        )
    else:
        status = "HALT"
        verdict = (
            f"CONTROL_INTEGRITY_FAILURE: SHA-256 valid = {controls_valid}, "
            f"pos/neg separation = {pos_neg_ok}."
        )

    return AuditReport(
        package="proteus-mine",
        version=__version__,
        suite=SUITE_II_NAME,
        stage_role="Suite II: Catalytic Triad Geometry Screening, pLDDT Stratification & TOST Non-Superiority Gate",
        status=status,
        verdict=verdict,
        metrics={
            "controls_sha256_valid": controls_valid,
            "positive_control_cleft_rate": round(float(pos["rate"]), 6),
            "negative_control_cleft_rate": round(float(neg["rate"]), 6),
            "inactivated_trap_s4_passes": int(traps["n_s4"]),
            "near_homolog_cleft_rate": round(float(hom["rate"]), 6),
            "dark_tail_cleft_rate": round(float(dark["rate"]), 6),
            "tost_pooled_p_non_superiority": round(float(tost.p_upper_non_superiority), 8),
            "tost_dark_tail_p_non_superiority": round(dark_tost_p, 8),
            "plddt_cliffs_delta_dark_vs_floor": round(
                float(confound.plddt_divergent_vs_baseline["cliffs_delta"]), 6
            ),
            "min_powered_sample_size_80pct": int(confound.powered_discovery_floor["min_n_power_80"]),
        },
        thresholds={
            "tost_margin_delta": float(delta),
            "tost_alpha": float(alpha),
            "pinned_composite_threshold": float(threshold),
        },
        seed=int(seed),
    )
