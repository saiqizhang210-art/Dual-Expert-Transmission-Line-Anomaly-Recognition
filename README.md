# Dual-Expert Transmission-Line Anomaly Recognition

Private release candidate; redistribution approval pending.

This repository documents the segmentation–detection dual-expert confidence-constrained decision method. It contains historical source scripts, configurations, archived predictions, metric replay and a portable Table 4 inference entry point. The separate asset directory contains the nine collected dataset directories, recovered historical split lists, 201 evaluation images and corresponding annotation files, and 42 collected checkpoints. The historical snapshot is not a fully portable training workflow.

## Quick start (CPU, Python 3.10+)

```bash
python3 tools/replay_table4.py
python3 tools/run_table4_portable.py --assets ../PAA_release_assets_private
```

The replay checks archived predictions and metrics; the second command checks input paths and identities. Neither runs training or inference. See [portable inference instructions](docs/PORTABLE_TABLE4.md) for optional CUDA inference, which has not yet been validated through the portable entry point. See that document for the observed software environment, not a verified historical dependency lockfile.

## Evaluation protocol and limitations

The 201-image evaluation set was not fully independent of earlier task-specific training. A historical audit identified exact matches for 73 evaluation images in early training or validation data and potential source-group matches for 110 additional images; the latter are not confirmed duplicates. Earlier split reconstructions and filename-based matches have limitations. The reported metrics are observations under the historical evaluation protocol, not unbiased generalization estimates; different prior training exposure may confound comparisons. See [evaluation limitations](docs/EVALUATION_LIMITATIONS.md) and `audit/` for the audit records.

## Data and checkpoints

The asset bundle is stored separately. See [private packaging and restoration](docs/PRIVATE_PACKAGING.md). Historical dataset YAML files retain original paths and may require adaptation. Training from scratch and supplementary scripts have not been verified on a new machine. Publication of images, annotations and checkpoints depends on applicable redistribution permissions and author approval. No public availability is claimed at this stage.

## Historical records

The original README is retained in `docs/README_INITIAL_DRAFT.md` after preparation. Original training scripts are unchanged. Some historical scripts train models or overwrite outputs; inspect before running. `SHA256SUMS.txt` belongs to the initial draft and is archived separately during preparation; the new manifest covers the current code snapshot.


## Licensing and Citation

- [Code and model licensing](CODE_LICENSE.md)
- [Dataset licensing](DATA_LICENSE.md)
- [Citation information](CITATION.md)

Please respect the applicable licenses and acknowledge
the original research when using these materials.
