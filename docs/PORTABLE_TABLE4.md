# Portable Table 4 entry point

This addendum supplements the original private draft README. Existing historical scripts and audit records are unchanged. The assets are separately stored in `PAA_release_assets_private` on the original server. Their publication and redistribution permissions have not been established.

## Check paths without GPU

From the code repository root:

```bash
python3 tools/run_table4_portable.py --assets ../PAA_release_assets_private
python3 tools/replay_table4.py
```

The first command checks the 201-image manifest against archived image identities and labels, checks the presence of the 201 annotation files (which may be empty), and checks the 15 checkpoint paths. The second recomputes archived metrics, not predictions. Neither command trains or runs inference. The checks do not establish image-content integrity, checkpoint loadability or evaluation independence.

## Optional GPU inference (not yet executed through this entry point)

```bash
python3 tools/run_table4_portable.py --assets ../PAA_release_assets_private --infer --output ../table4_new_inference --device 0
```

The wrapper imports the unmodified historical Stage11D6-V3 procedure, supplies portable image paths and checkpoints, preserves the original image identifiers and ground-truth mapping, and writes results to a new directory. It retains the historical thresholds, inference settings, and metric routines. No existing inference cache is reused. A compatible CUDA/PyTorch/Ultralytics environment is required; numeric equality of new inference results is not guaranteed. The original server's observed environment was Python 3.10.8, PyTorch 2.1.2+cu121, torchvision 0.16.2+cu121, Ultralytics 8.4.51, numpy 1.26.4 and pandas 2.3.3. This is an observed environment, not a verified historical lockfile.

Only the Table 4 inference entry point is adapted. Training and supplementary experiment scripts still need portable paths and separate validation. See `EVALUATION_LIMITATIONS.md` for the known overlap and limits of interpretation. No independent evaluation or retraining is claimed.
