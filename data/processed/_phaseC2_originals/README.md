# Phase C.2 ensemble source predictions (backup, 2026-07-26)

Copies of the `*_result.pkl` files whose cached `y_pred` arrays were the
inputs to the Phase C.2 ensemble analysis (minority-override rule,
0.8013 acc / 0.7933 F1). Backed up mid-session because the balanced-sampling
epoch resweep overwrites the shared output directories.

6 of the 7 Phase C.2 members are preserved here.

## MISSING: nslkdd_a3cad_balanced (10-epoch balanced HGSO, 0.7762 / 0.7546)

Not recoverable. That run dates from 2026-07-16, before `run_logger.py`
existed (added 2026-07-26), so it was never snapshotted under
`data/processed/_runs/`. The balanced-sampling epoch resweep's 20-epoch run
overwrote `data/processed/nslkdd_a3cad_balanced/a3cad_result.pkl` before this
backup was taken; the 30-epoch run then overwrote it again.

Its headline metrics survive in INTERNSHIP_PROGRESS.md (0.7762 acc /
0.7546 F1, recall N/DoS/Probe/R2L/U2R = 0.955/0.799/0.691/0.199/0.288), but
the per-sample `y_pred` array does not, so Phase C.2's exact 0.8013/0.7933
figure cannot be recomputed bit-for-bit. A fresh 10-epoch balanced-HGSO run
provides an equivalent (not identical — A3CAD runs are unseeded, ~1pp
variance) replacement member.

Lesson: the run_logger snapshot contract only protects runs made AFTER
2026-07-26. Any pre-existing shared-path artifact must be copied before
rerunning a config that writes to the same directory.
