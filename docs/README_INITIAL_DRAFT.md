# Dual-Expert Transmission-Line Anomaly Recognition

Private reproducibility draft — not ready for public release.

This draft preserves the historical source audit snapshot and archived experimental outputs for the segmentation–detection dual-expert confidence-constrained decision method. It does not contain the image datasets or model weights. The historical scripts retain their original paths and may require adaptation; some train or overwrite experiment outputs. Do not execute them blindly.

## CPU verification of Table 4

Python 3.10 or later; standard library only. From the repository root:

```bash
python3 tools/replay_table4.py
```

The script reconstructs decisions from archived confidence scores and verifies the per-seed metrics and their mean/sample standard deviation against the archived CSVs. No training or image inference is performed. This verifies arithmetic reproducibility, not independent generalization.

## Evaluation protocol

The fixed 201-image evaluation set is not fully independent of earlier task-specific training. See [Evaluation limitations](docs/EVALUATION_LIMITATIONS.md) and the audit CSVs. Reported scores are historical observations under the adopted protocol; unequal prior exposure may bias comparisons.

## Before public release

- Confirm rights to redistribute each dataset, annotation and weight; review source files for private information and credentials.
- Include recovered historical split manifests and verify the dataset and weight inventory against the original training configurations.
- Make training/inference entry points portable and validate them separately. The historical scripts are not yet a verified clean-room reproduction workflow.
- Obtain author approval and align manuscript disclosures with the documented audit.
