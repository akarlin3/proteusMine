"""Command-line interface for ``proteus-mine``."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .audit import evaluate_plddt_confound_and_powered_floor, run_tost_non_superiority
from .controls import (
    DEFAULT_PROTEUS_SEED,
    LOCKED_CONTROLS_MANIFEST,
    PINNED_COMPOSITE_THRESHOLD,
    verify_controls_manifest,
)
from .geometry import (
    StructureModel,
    generate_synthetic_hydrolase_ensemble,
    parse_structure_file,
    s0_dereplicate_sequences,
    score_catalytic_triad,
    score_cleft_exposure,
)


def _screen_cohort(
    models: Sequence[StructureModel], *, threshold: float = PINNED_COMPOSITE_THRESHOLD
) -> dict[str, Any]:
    s4_pass = 0
    s5_pass = 0
    records: list[dict[str, Any]] = []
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
            records.append(
                {
                    "model_id": m.model_id,
                    "plddt": m.mean_plddt,
                    "passes_cleft": cleft.passes_cleft_gate,
                    "composite_score": cleft.composite_score,
                    "exposure_percentile": cleft.exposure_percentile,
                    "og_sasa": cleft.og_sasa,
                    "foldseek_bits": m.foldseek_bits or 0.0,
                    "n_residues": n_ca,
                    "bits_per_residue": (m.foldseek_bits or 0.0) / n_ca,
                }
            )
    return {
        "n_total": len(models),
        "n_s4_triad": s4_pass,
        "n_s5_cleft": s5_pass,
        "conditional_cleft_rate": (s5_pass / s4_pass) if s4_pass > 0 else 0.0,
        "records": records,
    }


def _cmd_demo(args: argparse.Namespace) -> int:
    if getattr(args, "json", False):
        from .audit import run_audit

        report = run_audit(seed=int(args.seed), threshold=float(args.threshold))
        payload = report.to_json()
        print(payload)
        if getattr(args, "json_out", ""):
            with open(args.json_out, "w", encoding="utf-8") as fh:
                fh.write(payload)
                if not payload.endswith("\n"):
                    fh.write("\n")
        return 0 if report.status != "HALT" else 1

    seed = int(args.seed)
    threshold = float(args.threshold)

    manifest_check = verify_controls_manifest()
    ensemble = generate_synthetic_hydrolase_ensemble(seed=seed)

    # Stage S0 dereplication check across all generated sequences
    all_seqs = [
        (m.model_id, m.sequence)
        for cohort_models in ensemble.values()
        for m in cohort_models
    ]
    derep = s0_dereplicate_sequences(all_seqs, min_seq_id=0.95)

    cohort_order = [
        ("positive_controls", "Positive PETases (Controls)"),
        ("negative_controls", "Negative Ser-Hydrolases"),
        ("inactivated_traps", "Inactivated S165A Traps"),
        ("near_homologs_ge30", "Metagenomic >=30% Homologs"),
        ("dark_tail_lt20", "Metagenomic <20% Dark Tail"),
        ("random_floor", "Random Triad-Bearing Floor"),
    ]
    results: dict[str, dict[str, Any]] = {}
    for key, _label in cohort_order:
        results[key] = _screen_cohort(ensemble[key], threshold=threshold)

    hom = results["near_homologs_ge30"]
    dark = results["dark_tail_lt20"]
    floor = results["random_floor"]

    pooled_pet_k = int(hom["n_s5_cleft"] + dark["n_s5_cleft"])
    pooled_pet_n = int(hom["n_s4_triad"] + dark["n_s4_triad"])

    tost = run_tost_non_superiority(
        pooled_pet_k,
        pooled_pet_n,
        int(floor["n_s5_cleft"]),
        int(floor["n_s4_triad"]),
        delta=0.10,
        alpha=0.05,
        strata={
            "near_homologs_ge30": (int(hom["n_s5_cleft"]), int(hom["n_s4_triad"])),
            "dark_tail_lt20": (int(dark["n_s5_cleft"]), int(dark["n_s4_triad"])),
        },
    )

    confound = evaluate_plddt_confound_and_powered_floor(
        dark["records"],
        floor["records"],
        hom["records"],
        delta=0.10,
        alpha=0.05,
        seed=seed,
    )

    print("=" * 86)
    print(
        f"proteus-mine v1.0.0 | Structure-First Dark Proteome Screen & Audit (seed={seed})"
    )
    print("=" * 86)
    print(
        f"Locked Controls Manifest : {manifest_check['total_structures']} crystal structures "
        f"(SHA-256 valid={manifest_check['valid']}, DOI={LOCKED_CONTROLS_MANIFEST['zenodo_doi']})"
    )
    print(
        f"Stage S0 Dereplication   : {len(derep)}/{len(all_seqs)} non-redundant representatives "
        f"| Pinned S5 Line = {threshold:.4f}"
    )
    print("-" * 86)
    print(
        f"{'Cohort':<30} {'Total':>6} {'S4 Triad+':>10} {'S5 Cleft+':>10} {'S5|S4 Rate':>12}"
    )
    print("-" * 86)
    for key, label in cohort_order:
        r = results[key]
        rate_s = f"{100.0 * r['conditional_cleft_rate']:5.1f}%" if r["n_s4_triad"] > 0 else "  n/a "
        print(
            f"{label:<30} {r['n_total']:>6d} {r['n_s4_triad']:>10d} "
            f"{r['n_s5_cleft']:>10d} {rate_s:>12}"
        )
    print("-" * 86)
    print("TOST Non-Superiority Audit (margin delta = +/-10.0 pp vs Random Floor):")
    print(f"  Pooled Screen vs Floor : {tost.verdict}")
    if tost.strata_results:
        for s_key, s_res in tost.strata_results.items():
            print(f"  Stratum [{s_key:<18}] : {s_res['verdict']}")
    print("-" * 86)
    print(
        f"pLDDT Confound & Floor   : Cliff's delta (dark vs floor) = "
        f"{confound.plddt_divergent_vs_baseline['cliffs_delta']:+.3f} | "
        f"Matched dark rate = {100.0 * confound.matched_plddt_rescreen['matched_rate']:.1f}% | "
        f"Min N (80% power) = {confound.powered_discovery_floor['min_n_power_80']}"
    )
    print("=" * 86)

    if args.json_out:
        payload = {
            "seed": seed,
            "pinned_threshold": threshold,
            "manifest_check": manifest_check,
            "cohorts": {
                k: {kk: vv for kk, vv in v.items() if kk != "records"}
                for k, v in results.items()
            },
            "tost_pooled_verdict": tost.verdict,
            "tost_strata": tost.strata_results,
            "plddt_confound": confound.matched_plddt_rescreen,
            "powered_floor": confound.powered_discovery_floor,
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
    return 0 if manifest_check["valid"] else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    from .audit import run_audit

    report = run_audit(seed=int(args.seed), threshold=float(args.threshold))
    if getattr(args, "json", False):
        print(report.to_json())
    else:
        print(report.summary_line())
        for k, v in report.metrics.items():
            print(f"  {k}: {v}")
    return 0 if report.status != "HALT" else 1


def _cmd_screen_pdb(args: argparse.Namespace) -> int:
    model = parse_structure_file(args.pdb_path)
    threshold = float(args.threshold)
    triad = score_catalytic_triad(model)
    cleft = None
    if triad.passes and triad.ser_res_id is not None:
        cleft = score_cleft_exposure(
            model, triad.ser_res_id, chain_id=triad.chain_id, threshold=threshold
        )

    report: dict[str, Any] = {
        "model_id": model.model_id,
        "mean_plddt": round(model.mean_plddt, 4),
        "s4_triad": {
            "passes": triad.passes,
            "chain_id": triad.chain_id,
            "ser_res_id": triad.ser_res_id,
            "his_res_id": triad.his_res_id,
            "acid_res_id": triad.acid_res_id,
            "acid_res_name": triad.acid_res_name,
            "ser_og_his_ne2_dist": triad.ser_og_his_ne2_dist,
            "his_nd1_acid_dist": triad.his_nd1_acid_dist,
            "ser_cb_og_ne2_angle_deg": triad.ser_cb_og_ne2_angle_deg,
            "proton_relay_angle_deg": triad.proton_relay_angle_deg,
            "oxyanion_donor_count": triad.oxyanion_donor_count,
            "active_site_rmsd": triad.active_site_rmsd,
            "best_reference_template": triad.best_reference_template,
        },
        "s5_cleft": (
            {
                "passes_cleft_gate": cleft.passes_cleft_gate,
                "composite_score": cleft.composite_score,
                "threshold": cleft.threshold,
                "exposure_percentile": cleft.exposure_percentile,
                "exposure_rg_norm": cleft.exposure_rg_norm,
                "og_sasa": cleft.og_sasa,
                "cleft_depth": cleft.cleft_depth,
                "shell_hydrophobicity": cleft.shell_hydrophobicity,
                "net_shell_charge": cleft.net_shell_charge,
                "aromatic_clamp_count": cleft.aromatic_clamp_count,
            }
            if cleft is not None
            else None
        ),
        "petase_like_candidate": bool(triad.passes and cleft is not None and cleft.passes_cleft_gate),
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Structure      : {model.model_id} (mean pLDDT/B = {model.mean_plddt:.3f})")
        if not triad.passes:
            print("Stage S4 Triad : FAIL (no intact Ser-His-Asp/Glu + oxyanion hole triad)")
            print("Final Verdict  : REJECTED at Stage S4")
        else:
            assert cleft is not None
            print(
                f"Stage S4 Triad : PASS ({triad.chain_id}:SER{triad.ser_res_id}-"
                f"HIS{triad.his_res_id}-{triad.acid_res_name}{triad.acid_res_id}, "
                f"d_SH={triad.ser_og_his_ne2_dist:.2f} A, RMSD={triad.active_site_rmsd:.2f} A vs "
                f"{triad.best_reference_template})"
            )
            gate_str = "PASS" if cleft.passes_cleft_gate else "FAIL"
            print(
                f"Stage S5 Cleft : {gate_str} (composite={cleft.composite_score:+.4f} vs "
                f"{cleft.threshold:+.4f}, exposure_pct={cleft.exposure_percentile:.3f}, "
                f"SASA={cleft.og_sasa:.1f} A^2)"
            )
            verdict_str = (
                "PETASE-LIKE SURFACE-CLEFT CANDIDATE"
                if report["petase_like_candidate"]
                else "BURIED / NON-PETASE SERINE HYDROLASE"
            )
            print(f"Final Verdict  : {verdict_str}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="proteus-mine",
        description=(
            "proteus-mine: Structure-first metagenomic dark proteome catalytic triad "
            "and cleft exposure screening & statistical non-superiority audit."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run seeded (1729) S0-S5 catalytic triad/cleft screen and TOST non-superiority audit.",
    )
    p_demo.add_argument("--seed", type=int, default=DEFAULT_PROTEUS_SEED, help="PCG64 seed (default: 1729)")
    p_demo.add_argument(
        "--threshold",
        type=float,
        default=PINNED_COMPOSITE_THRESHOLD,
        help=f"Stage S5 composite decision line (default: {PINNED_COMPOSITE_THRESHOLD})",
    )
    p_demo.add_argument("--json-out", type=str, default="", help="Optional JSON summary path")
    p_demo.add_argument(
        "--json",
        action="store_true",
        help="Emit standardized AveryCorp AuditReport JSON diagnostic.",
    )
    p_demo.set_defaults(func=_cmd_demo)

    p_audit = sub.add_parser(
        "audit",
        help="Run Suite II catalytic triad screening, pLDDT stratification & TOST non-superiority audit.",
    )
    p_audit.add_argument("--seed", type=int, default=42, help="PCG64 seed (default: 42)")
    p_audit.add_argument(
        "--threshold",
        type=float,
        default=PINNED_COMPOSITE_THRESHOLD,
        help=f"Stage S5 composite decision line (default: {PINNED_COMPOSITE_THRESHOLD})",
    )
    p_audit.add_argument("--json", action="store_true", help="Emit machine-readable AuditReport JSON.")
    p_audit.set_defaults(func=_cmd_audit)

    p_scr = sub.add_parser(
        "screen-pdb",
        help="Screen a single PDB or mmCIF coordinate file through Stages S4 (triad) and S5 (cleft).",
    )
    p_scr.add_argument("pdb_path", type=str, help="Path to input .pdb or .cif/.mmcif file")
    p_scr.add_argument(
        "--threshold",
        type=float,
        default=PINNED_COMPOSITE_THRESHOLD,
        help=f"Stage S5 composite decision line (default: {PINNED_COMPOSITE_THRESHOLD})",
    )
    p_scr.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_scr.set_defaults(func=_cmd_screen_pdb)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
