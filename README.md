# Cross Dataset Evaluation of Induction Motor Vibration Fault Classifiers Across Operating Conditions and Test Rigs

This repository contains analysis code, derived feature tables, saved results, and the Figures 1–11 exports for a study of induction-motor vibration fault classification across the University of Ottawa and MCC5-THU datasets.

## Contents

- `code/` — feature extraction, evaluation, audit, and figure-generation scripts.
- `data/` — recording manifests and derived feature tables used by the analysis. Raw sensor archives are not included.
- `results/` — saved metrics, predictions, confidence intervals, and confusion tables.
- `figures/` — Figures 1–11 in PNG, PDF, and EPS formats.

## Data sources

The raw University of Ottawa and MCC5-THU datasets are not redistributed here. Obtain them from their original publishers and follow their access and reuse terms. Cite the original dataset publications when using this package. Confirm the appropriate data access links and citations before public release.

## Reproducibility

The scripts use package-relative paths where practical. A clean-checkout execution has not been verified. Some processing scripts require source data under `data/raw/`, which is not included. Software dependencies and exact dataset versions should be documented alongside any formal publication release.

## Provenance

The package contains outputs from multiple study variants. Select the files that match the manuscript version being shared. The MCC5 local archive audit notes differences from the published dataset description; refer to the original dataset documentation and describe any verified discrepancy accurately.
