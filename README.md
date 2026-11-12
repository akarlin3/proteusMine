# proteusMine (`proteus-mine`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20758580.svg)](https://doi.org/10.5281/zenodo.20758580)

**Structure-First Dark Proteome Catalytic Triad Screening, Active-Site Cleft Gating & Statistical Non-Superiority Audit**

`proteus-mine` is the standalone, pure-NumPy/SciPy scientific software library accompanying the AveryCorp *Proteus* investigation (*"Structure-first mining of the metagenomic dark proteome yields no enrichment for PETase-like catalytic clefts beyond detectable sequence homology"*, Zenodo DOI: [`10.5281/zenodo.20758580`](https://doi.org/10.5281/zenodo.20758580)).

All stochastic ensemble generators and `pLDDT` confound subsamplers use `numpy.random.PCG64` seeded at `1729` for bit-exact cross-platform reproducibility with zero external C structure-parsing dependencies.

---

## AveryCorp Scientific Suites Architecture

`proteusMine` is a core pillar of **Suite II** in the **AveryCorp Open Scientific Software Ecosystem**, sharing a standardized `AuditReport` diagnostic schema (`proteus-mine audit --json` / `run_audit()`) across two non-overlapping suites:

- **Suite I: Clinical Quantitative-MRI Trust Spine (`Diagnose -> Calibrate -> Benchmark`)**
  - [`sextantIVIM`](https://github.com/akarlin3/sextantIVIM) (Stage 1: Identifiability & Railing Gate) -> [`conformalIVIM`](https://github.com/akarlin3/conformalIVIM) (Stage 2: Conformal UQ & Drift Gate) -> [`IVIMBench`](https://github.com/akarlin3/IVIMBench) (Stage 3: DRO Phantoms & Closed-Loop RT Benchmark).
- **Suite II: Scientific Identifiability & Null-Audit Suite**
  - [`weakSINDY`](https://github.com/akarlin3/weakSINDY): Weak-form fractional PDE/ODE identifiability & ensemble inclusion gate ·
  - [`chimeraAnneal`](https://github.com/akarlin3/chimeraAnneal): Absorbing collapse vs. transient graze separation & finite-size hazard gate ·
  - **[`proteusMine`](https://github.com/akarlin3/proteusMine) (*This Package*)**: Catalytic triad geometry screening, `pLDDT` stratification & TOST non-superiority gate.

---

## Core Architecture

1. **Minimal 3D Coordinate Parsing & Seeded Ensembles (`proteus_mine.geometry`)**
   - Dependency-free Model-1 standard amino-acid `ATOM` parsers for both fixed-column `.pdb` (`parse_pdb_string`) and `_atom_site` `.cif`/`.mmcif` (`parse_mmcif_string`, `parse_structure_file`) files.
   - Stage S0 k-mer/identity sequence dereplication (`s0_dereplicate_sequences`) without homology gating.
   - `generate_synthetic_hydrolase_ensemble(seed=1729)`: Deterministic `PCG64` 3D $\alpha/\beta$-hydrolase benchmark generator spanning surface-groove PETases, lid-buried non-PET serine hydrolases, `S165A` catalytic traps, `>=30%` near-homologs, `<20%` dark-tail decoys, and a powered random triad-bearing floor.
2. **Stages S4 & S5 Geometric & Physicochemical Gating (`proteus_mine.geometry`)**
   - `score_catalytic_triad`: Unsupervised 3D Ser–His–Asp/Glu proton-relay graph search (`d(Ser OG, His NE2) <= 3.5 A`, `d(His ND1, Asp/Glu O) <= 3.6 A`), tetrahedral nucleophilic/relay bond-angle checks, outward-hemisphere backbone-NH oxyanion-hole convergence (`>= 2` amide donors within `3.6 A`), and Kabsch SVD active-site RMSD against locked *Is*PETase (`6EQE`) and wild-type LCC (`4EB0`) templates.
   - `score_cleft_exposure`: Shrake–Rupley Fibonacci-sphere solvent-accessible surface area (`SASA`), scale-invariant $\mathrm{C}_\alpha$-centroid peripherality percentile, steric overhanging-lid ray occlusion, shell Kyte–Doolittle hydrophobicity, formal electrostatic balance, aromatic subsite clamp count, and evaluation against the pre-registered composite decision line (`-1.1587`).
3. **SHA-256 Locked Reference Controls (`proteus_mine.controls`)**
   - `LOCKED_CONTROLS_MANIFEST` & `REFERENCE_ACTIVE_SITE_TEMPLATES`: Runtime SHA-256-verified metadata and active-site reference coordinates for the 35-crystal-structure benchmark (10 verified PETases/cutinases, 1 `S165A` catalytic trap `6THS`, and 24 negative lipases, esterases, cholinesterases, and proteases).
4. **Statistical Non-Superiority & Confound Audit (`proteus_mine.audit`)**
   - `run_tost_non_superiority`: Two One-Sided Tests (TOST) equivalence within $\pm\Delta$ (`10.0` percentage points, $\alpha = 0.05$) and one-sided non-superiority ($H_0: p_{\text{cand}} - p_{\text{base}} \ge \Delta$), with stratified evaluation across `>=30%` near-homologs vs. `<20%` dark-tail cohorts.
   - `evaluate_plddt_confound_and_powered_floor`: Mann–Whitney $U$, two-sample Kolmogorov–Smirnov, and rank-biserial Cliff's $\delta$ fold-confidence comparisons, seed-`1729` histogram-matched `pLDDT` re-screening, bits-per-residue information gradient, and minimum powered sample-size floors.

---

## Installation

```bash
pip install -e .
# With test/build tooling:
pip install -e ".[dev]"
```

---

## Quickstart

### Python API

```python
from proteus_mine import (
    generate_synthetic_hydrolase_ensemble,
    run_tost_non_superiority,
    score_catalytic_triad,
    score_cleft_exposure,
    verify_controls_manifest,
)

assert verify_controls_manifest()["valid"]

ensemble = generate_synthetic_hydrolase_ensemble(seed=1729)
pet_model = ensemble["positive_controls"][0]

s4 = score_catalytic_triad(pet_model)
s5 = score_cleft_exposure(pet_model, s4.ser_res_id, chain_id=s4.chain_id)
print(f"S4 triad={s4.passes} (RMSD={s4.active_site_rmsd:.2f} A) | S5 cleft={s5.passes_cleft_gate} ({s5.composite_score:+.3f})")

# Audit empirical Proteus PET-branch (96/294) vs enlarged random triad-bearing floor (105/209)
audit = run_tost_non_superiority(
    96, 294, 105, 209, delta=0.10, strata={"dark_tail_lt20": (0, 22)}
)
print(audit.verdict)
```

### Command-Line Interface

```bash
# Run the seeded (1729) S0-S5 screening & TOST non-superiority audit demo
proteus-mine demo

# Screen an individual PDB or mmCIF coordinate file
proteus-mine screen-pdb path/to/candidate.pdb --json
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite the companion Zenodo archive (`10.5281/zenodo.20758580`). Licensed under the [MIT License](LICENSE).
