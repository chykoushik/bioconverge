# BioConverge

[![PyPI version](https://img.shields.io/pypi/v/bioconverge.svg?cacheSeconds=300)](https://pypi.org/project/bioconverge/)
[![Python versions](https://img.shields.io/pypi/pyversions/bioconverge.svg)](https://pypi.org/project/bioconverge/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

BioConverge is a Python framework for patient-level biological score integration, convergence analysis, model fragility and biological hypothesis annotation.

It quantifies relationships between biological scores, separates biological activity from score dispersion, identifies patient archetypes and evaluates their stability. Reference-based analysis supports patient-level assessment of deviations from biological score relationships. Model fragility analysis evaluates local prediction sensitivity when trained models and aligned inputs are supplied.

BioConverge supports bioinformatics, computational biology, cancer informatics and multi-omics research. Applications include triple-negative breast cancer (TNBC) and glioblastoma (GBM).

The framework operates on user-prepared biological scores. Database annotations and computational hypotheses are exploratory and require independent empirical validation.

## Installation

Requires **Python 3.10 or newer**.

```bash
pip install bioconverge
```

Upgrade an existing installation:

```bash
pip install --upgrade bioconverge
```

Install a specific version:

```bash
pip install bioconverge==0.3.0
```

Optional features have separate extras. For example:

```bash
pip install "bioconverge[topology,report]"
```

See [installation options](docs/getting-started.md).

## Features

- Pairwise biological score correlations with bootstrap confidence intervals.
- Legacy and bounded dispersion-based convergence analysis.
- Separate quantification of biological activity and score disagreement.
- Reference-based patient-level biological relationship deviations.
- Explicit score direction alignment.
- Missing-measurement handling and fixed-reference scoring.
- KMeans patient archetypes and configurable bootstrap stability analysis.
- Patient-level out-of-bag assignment frequencies.
- Model fragility analysis using numerical or automatic differentiation.
- Central finite differences and feature-scale-adjusted gradients.
- Optional gradient topology analysis.
- Biological database annotation with evidence provenance.
- Survival association analysis and validation-aware reporting.
- Explicit analysis states for missing evidence and unavailable operations.

## Quick start

The following values are illustrative and do not represent measured research results. The example runs without external requests.

```python
import pandas as pd
import bioconverge as bc

scores = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4", "P5", "P6"],
    "immune_score": [0.8, 0.7, 0.2, 0.3, 0.6, 0.1],
    "genomic_score": [0.2, 0.4, 0.9, 0.7, 0.5, 0.8],
})

checks = bc.validate(scores, n_archetypes=2, random_state=42)
checks.raise_for_errors()

result = bc.integrate(
    scores,
    n_archetypes=2,
    n_bootstrap=100,
    random_state=42,
)

print(result.concordance())
print(result.archetypes())
print(result.statuses())

result.report("bioconverge_report")
```

Use one row per patient and one numeric column per biological score. Patient IDs must be unique. Reports require a new or empty directory.

See [input requirements](docs/input-data.md) and [working examples](docs/examples.md).

## Four layers

| Layer | Functionality | Required inputs |
|---|---|---|
| 1. Concordance and archetypes | Score correlations, convergence, dispersion, reference deviations, KMeans clustering and bootstrap stability | Patient-level biological scores |
| 2. Model fragility | Local model sensitivity, feature-scale-adjusted gradients, model agreement and optional gradient topology | Trained models and aligned features |
| 3. Hypothesis annotation | Biological process metadata, database annotations and evidence provenance | Score metadata |
| 4. Validation-aware analysis | Survival associations, evidence assessment and validation availability | Outcomes or other validation inputs |

Optional analyses depend on the supplied inputs and installed dependencies. Missing topology packages do not prevent core model fragility analysis.

See the [analysis layer guide](docs/layers.md).

## Biological convergence

BioConverge provides complementary approaches to biological score convergence.

The legacy convergence method remains available for backward compatibility and reproducibility.

Version 0.3.0 introduces dispersion-based convergence as an opt-in method through `dispersion_profiles()`. Biological activity and disagreement are quantified separately using standardized biological scores.

Available measures include:

- Mean standardized biological activity.
- Standard deviation.
- Mean absolute deviation.
- Mean pairwise absolute difference.
- Bounded convergence.

Bounded convergence is defined as:

```text
C = 1 / (1 + SD)
```

Higher values indicate lower dispersion among standardized biological scores.

Score directions can be specified explicitly. Constant reference scores are excluded from dispersion calculations. Missing target measurements remain missing, and dispersion is undefined when fewer than two usable measurements are available.

Bounded convergence measures numerical agreement between standardized scores. It does not independently establish biological coordination, mechanistic interaction or clinical significance.

## Reference-based analysis

The `reference_deviations()` function evaluates patient-level deviations from pairwise biological score relationships estimated using a reference dataset.

Reference-based analysis supports:

- Independent reference and target datasets.
- Single-patient and batch evaluation.
- Fixed-reference normalization.
- Signed pairwise residuals.
- Standardized reference deviations where estimable.
- Explicit handling of deterministic relationships.
- Missing measurements and insufficient reference information.

With a fixed reference, patient-level scoring is independent of the composition of the target batch.

Undefined standardized deviations are retained as missing values rather than replaced with zero or silently removed.

## Archetypes and stability

Patient archetypes are identified using KMeans clustering of biological score profiles.

Bootstrap analysis evaluates the reproducibility of cluster assignments using the adjusted Rand index.

Version 0.3.0 adds configurable bootstrap fit limits, optional preprocessing refitting within bootstrap samples and patient-level out-of-bag assignment frequencies.

Cluster assignments are exploratory. Low stability indicates limited support for reproducible discrete patient archetypes.

## Model fragility

Model fragility analysis quantifies local prediction sensitivity to changes in model inputs.

Supported model interfaces include scikit-learn, PyTorch and TensorFlow.

The framework supports:

- Forward and central finite differences.
- Automatic differentiation for supported neural network models.
- Feature-scale-adjusted gradients.
- Individual and aggregate model sensitivity.
- Gradient cancellation and model consistency analysis.
- Optional gradient topology.

Feature-scale adjustment allows sensitivity to be expressed relative to specified feature-scale changes.

Model fragility measures local sensitivity. It does not independently establish predictive accuracy, calibrated uncertainty, causal effects or clinical utility.

## Validation and evidence

`validate()` checks inputs without running analyses or querying databases.

`result.statuses()` records `completed`, `skipped`, `failed` and `unavailable` states. Component reasons should be inspected alongside layer states.

STRING, Enrichr and other external resources may fail or return no results.

Unavailable evidence is not negative biological evidence. Database annotation is not empirical validation. Survival association does not validate every annotated biological process.

Tier C denotes exploratory and unvalidated evidence.

BioConverge does not provide automatic Tier A/B promotion, empirical METABRIC replication or an empirical Lehmann benchmark.

See [validation](docs/validation.md) and [reproducibility](docs/reproducibility.md).

## Research applications

BioConverge can be applied to biological score integration across cancer cohorts and other biological systems.

Example applications include:

- Triple-negative breast cancer (TNBC).
- Glioblastoma (GBM).
- Genomic instability and immune activity.
- Proliferation and pathway activity.
- Patient-level biological heterogeneity.
- Reference-based molecular profile assessment.
- Predictive model sensitivity.
- Exploratory biological hypothesis generation.

The framework is intended for research use. It is not a clinical diagnostic or treatment decision system.

## Version 0.3.0

This release extends the existing four-layer architecture with:

- Opt-in dispersion-based convergence.
- Separate biological activity and disagreement measures.
- Reference-based patient-level relationship deviations.
- Batch-independent scoring with fixed references.
- Explicit handling of missing measurements and deterministic relationships.
- Configurable bootstrap stability analysis.
- Patient-level out-of-bag assignment frequencies.
- Central finite differences and feature-scale-adjusted fragility analysis.

Existing numerical defaults are preserved for backward compatibility.

See [CHANGES.md](CHANGES.md) for release history.

## Documentation

- [Getting started](docs/getting-started.md)
- [Input data](docs/input-data.md)
- [Analysis layers](docs/layers.md)
- [Validation and states](docs/validation.md)
- [Examples](docs/examples.md)
- [Reproducibility](docs/reproducibility.md)
- [Troubleshooting](docs/troubleshooting.md)

## Citation

Cite the software as **Koushik C. BioConverge, version 0.3.0**, with the [repository URL](https://github.com/chykoushik/bioconverge).

Record the version actually used and cite the data resources separately.

No journal citation or DOI is specified for this release.

## License and support

BioConverge uses the [MIT License](LICENSE).

- [GitHub repository](https://github.com/chykoushik/bioconverge)
- [PyPI package](https://pypi.org/project/bioconverge/)
- [Release history](https://github.com/chykoushik/bioconverge/tags)
- [Issue tracker](https://github.com/chykoushik/bioconverge/issues)
