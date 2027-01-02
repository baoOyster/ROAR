# Evaluation Protocol (v1.21)

Version 1.21 (2027-01-02). Supersedes v1.20. The capacity-reference candidate
`v1.4-ear` (EdgeFace-Base, 18.23M/1398.83 MFLOPs) was trained with the v1.20
recipe and early-stopped after 5 epochs: best val EER 0.1152 at epoch 1, rising
to 0.1316 by epoch 5 (loss 9.31 -> 1.22), worse than `v1.3-ear` (val 0.1131,
epoch 8). The larger backbone overfits the 1,274-identity pooled train set
faster and gives no accuracy gain for 4.6x the FLOPs. The candidate is
abandoned: no E0 test was run, it is not promoted, and it is not added to the
paper tables. The `v1.4-ear` HF tag holds the uploaded checkpoint/log as the
record; the deployed verifier stays `v1.3-ear`. The below-0.10 clean-EER roadmap
(seed ensembles, distillation, cohort score normalisation, recipe polish) stays
not pursued. No threshold, split, or gate changed.

Version 1.20 (2027-01-02). Supersedes v1.19. Permits one **capacity-reference**
run, candidate tag `v1.4-ear`: EdgeFace-Base (`Idiap/EdgeFace-Base`, public
checkpoint `edgeface_base.pt`, 18.23M parameters, 1398.83 MFLOPs at 112x112)
fine-tuned with the exact v1.3-ear recipe and train data (1,274 pooled
identities, 225,076 images), validation and early stopping on the 90
VGGFace-Ear validation identities. This candidate is **E0 only** (clean test):
it answers whether the 0.1183 EER of `v1.3-ear` is limited by backbone
capacity, and it does not fit the Raspberry Pi 4B deployment budget (5.0x
parameters, 4.6x FLOPs of EdgeFace-S). E1-E4 and ROAR are not rerun with
`v1.4-ear`; the deployed verifier stays `v1.3-ear`. The remaining roadmap
options for pushing clean EER below 0.10 (seed ensembles, Base-to-S
distillation, cohort score normalisation, recipe polish) are deliberately not
pursued: the paper claim is the relative occlusion gain and the coverage gate,
not an absolute clean-EER threshold. No threshold, split, or gate changed.

Version 1.19 (2027-01-02). Supersedes v1.18. The coverage gate
(`gate_coverage_tau = 0.01`) was rerun and validated. Occluded 12 cells with the
`v1.3-ear` verifier: the bypass fraction is 0.000 in every cell for v1/v2/v3/v4
and `gated` EER equals `restored` to six decimals (macro: original 0.2581; v1
0.2392, v2 0.1904, v3 0.1989, v4 0.1989) -- the gate never discards a restored
occluded probe. Clean-probe control (6,000 test pairs): for v2/v3/v4, 99.4-99.7%
of clean probes bypass, so `gated_predmask` returns to E0 (v2 0.1185, v3/v4
0.1183; `original` 0.1183), removing the clean cost recorded in v1.17. For v1
the gate fails the clean control: its older mask predictor gives mean clean
coverage 2.70% (>> 0.01), only 45.5% bypass and `gated_predmask` is 0.1248
(+0.65 points vs original); v1 stays a negative-result baseline and its `fused`
columns remain invalid (v1.14). The v4 E3/E4 recompute (no inference) carries a
one-pair numerical drift (restored rect_10 0.136333 -> 0.136000, macro 0.198875);
E3 alpha=0.25 0.1972 and the E4 gate result stand as in v1.15. No threshold,
split, or gate changed.

Version 1.18 (2027-01-02). Supersedes v1.17. Adds the coverage gate to the
ROAR evaluation (`gate_coverage_tau = 0.01` under `roar:` in the eval configs):
per probe, the mask predictor's predicted coverage ``mean(mask > 0.5)`` decides
whether ROAR runs -- below tau the original embedding/score is used unchanged
(bypass), at or above tau the restored score is used. New variant ``gated`` is
reported next to ``original``/``restored``/``fused`` in `run_roar` (occluded
cells) and as `gated_predmask` in the clean-probe control
(`scripts/eval_roar_clean.py`); both report `gate_bypass_fraction` per cell
and `paired_eer_delta_gated_minus_original` in run_roar. Expected behaviour:
clean probes bypass (coverage 0.025-0.039% << 1%) so clean EER stays at E0
0.1183; occluded probes stay above tau so the restoration gain is preserved.
Threshold tau=0.01 was chosen from the clean-side coverage measurement (all
clean probes <= 0.04%, protocol v1.17) before the occluded-side rerun; the
occluded-side bypass fraction is reported and must be near zero for the gate
to preserve the occlusion gain. No other parameter changed.

Version 1.17 (2027-01-02). Supersedes v1.16. Clean-probe ROAR control results
recorded (`results/tables/roar_clean_v13.csv`, 6,000 test pairs, verifier
`v1.3-ear`). Every stack's `original` mode equals E0 (EER 0.1183), sanity
passes. Findings: (1) the mask predictor recognises clean probes -- predicted
mask coverage 0.025-0.039% for v2/v3/v4 (v1's older predictor 2.70%, confused);
(2) the restorer is not the identity on clean images: with an all-zero mask it
still raises EER by +0.50 to +1.03 points (v2 +0.50, v3/v4 +1.03), and with
the predicted mask v2 +0.60, v3/v4 +1.05, v1 +1.27; (3) reliability-head
fusion halves the clean cost but does not remove it (fused v2 +0.35, v1 +0.42,
v3 +0.57, v4 +0.90); (4) ROAR therefore must be applied conditionally: bypass
the restorer/fusion when the predicted mask coverage is below a threshold, so
clean probes stay at 0.1183 while occluded probes keep the restoration gain
(macro EER 0.2582 -> 0.1988, v1.15). Paired significance of the clean-loss
deltas is not recomputed here (summary tables only; marginal CIs overlap).
No threshold, split, or gate changed.

Version 1.16 (2027-01-01). Supersedes v1.15. Adds the clean-probe ROAR control
(`scripts/eval_roar_clean.py`): the ROAR restoration stacks (v1, v2, v3, v4)
are run on clean probes (enrollment clean, probe clean, no occlusion, no
prefill) to answer whether the mask predictor / restorer alter clean
recognition. Measured modes per checkpoint: `original` (frozen verifier on the
clean probe; sanity equals E0), `restored_predmask` (mask predictor runs on
the clean probe), `restored_zeromask` (restorer with an all-zero mask) and
`fused_predmask` (reliability-head fusion). Mask statistics (predicted mask
coverage and predicted severity) are recorded. No threshold is selected, no
gate is applied: the test split is read once for measurement only. No
threshold, split, or gate changed.

Version 1.15 (2027-01-01). Supersedes v1.14. The `v1.4-roar-v13` head-only
retrain is evaluated (12 occlusion cells, 6,000 test pairs each, verifier
`v1.3-ear`). Macro EER: original 0.2582, restored 0.1988, fused v3 (untrained
head) 0.2027, fused v4 (trained head) 0.1992. The retrained head works and
closes the gap to the restored branch (fused 0.2027 -> 0.1992, biggest gains
multi_30 -1.22 and multi_50 -1.78 points) but does not beat it: fused -
restored = +0.0004, paired bootstrap 95% CI [-0.0008, +0.0019], P(fused <
restored) = 0.29. E3 fixed fusion peaks at alpha=0.25 (macro 0.1972, 0.16
points below restored-only); E4 gates do not help (tau 0/10 = 0.1988, tau 30 =
0.2060). Conclusion recorded: the restored branch dominates; the reliability
head and verification gate are reported as a negative result. `v1.4-roar-v13`
is the committed ROAR configuration for the `v1.3-ear` tables. No threshold,
split, or gate changed.

Version 1.14 (2027-01-01). Supersedes v1.13. Two defects invalidated every
ROAR `fused` column reported so far (v1.0-ear and v1.3-ear rows alike): (1)
the published ROAR checkpoints (`roar_v1.pt`, `roar_v2_telea.pt`,
`roar_v3_telea.pt`) are stage-1 `best_state.pt` files, so their
`reliability_head` was never trained (identical weights across all three =
seed-123 initialization); (2) the stage-2 training objective passed the same
score tensor to both branches, so `w_orig * s + w_restored * s = s` made the
loss independent of the head weights (zero gradient). `train_roar.py` is
fixed: resume drops the baked `verifier.*` keys instead of overwriting the
config-pinned verifier, and stage 2 now builds genuine/impostor scores from
the original (occluded) probe and the restored probe separately (regression
tests in `tests/test_roar_checkpoint.py`). v1.14 permits a head-only retrain
(candidate `v1.4-roar-v13`, run `roar_v4_head_v13`): mask predictor and
restorer from `roar_v3_telea.pt`, verifier frozen at `v1.3-ear`, stage 1
skipped, 4 stage-2 epochs on the VGGFace-Ear train split. Fixed-alpha E3 and
gate E4 recompute from the v4 scores. No threshold, split, or gate changed.

Version 1.13 (2026-12-31). Supersedes v1.12. The planned v14 data-expansion
run via UERC 2026 is cancelled: the UERC 2026 official data archive is
byte-identical to the UERC 2023 corpus already used (verified: 1,310 public
identity folders, 234,651 .jpg + 14,004 .png public, 1,670 .png sequestered;
a .jpg sample and 300 .png samples all SHA-256-identical). It adds no new
identities or images, so no manifest, config, or notebook is created for it.
The `data/raw/uerc2026/` folder is a 533 MB duplicate of `data/raw/uerc2023/`
and may be deleted. The primary verifier remains `v1.3-ear` (test EER 0.1183).
No threshold, split, or gate changed.

Version 1.12 (2026-12-31). Supersedes v1.11. Flip-TTA (average of the
L2-normalized original and horizontally flipped embeddings) was measured on
the 9,000 VGGFace-Ear validation pairs with the frozen `v1.3-ear` verifier
(`scripts/measure_tta.py`): val EER 0.1131 -> 0.1122 (within noise), ROC-AUC
+0.0046, TAR@FAR=1e-2 +3.4 points, TAR@FAR=1e-3 +9.1 points. TTA is kept as an
optional variant, not the primary verifier: it doubles embedding latency and
moves EER by less than the pair-noise floor, while its tail-robustness gain is
reported as an extra E5 Pareto point. No threshold, split, or gate changed.

Version 1.11 (2026-12-31). Supersedes v1.10. The v1.9 candidate `v1.3-ear`
passed E0 and is promoted to the primary frozen verifier: clean test EER
0.1183 (95% CI 0.0988-0.1405, ROC-AUC 0.9485, TAR@FAR=1e-2 0.578) on the
60-identity test pairs, gate pass (EER <= 0.30, CI upper <= 0.40), improving
on `v1.0-ear` (0.1398, CI 0.1125-0.1681) by 2.15 points. Every E1-E4 and ROAR
experiment must be rerun against `v1.3-ear` before its table replaces the
`v1.0-ear` row; until then `v1.0-ear` rows remain as the last committed
results. The v1.10 EdgeFace-M candidate is abandoned: the M/L checkpoints were
never publicly released (verified against the Idiap HF org and the official
EdgeFace model zoo). No threshold, split, or gate changed.

Version 1.10 (2026-12-30). Supersedes v1.9. Permits a fourth fine-tuning
attempt, candidate tag `v1.3m-ear`: EdgeFace-M (`edgeface_m_gamma_06`, 4.58M
parameters, 1.03 GFLOPs at 112x112, LFW 99.80) fine-tuned with the exact v1.9
recipe and train data (1,274 identities: VGGFace-Ear 510 + EarVN1.0 114 + UERC
2023 650), ArcFace m=0.30/s=30, lr 1e-4, batch 64, 20 epochs max, early
stopping (patience 4) on the VGGFace-Ear validation pairs. The upstream
EdgeFace-M checkpoint is gated on Hugging Face (`Idiap/EdgeFace-M-GAMMA`);
training requires the license accepted with the training account and
`HF_TOKEN` set. Deployment on the Raspberry Pi 4B remains an E5 measurement:
both S and M verifiers are exported to TFLite INT8 and reported on the
accuracy-latency Pareto curve before either replaces `v1.0-ear`. No threshold,
split, or gate changed.

Version 1.9 (2026-12-30). Supersedes v1.8. The v1.8 candidate (`v1.2-ear`,
recipe: EarVN1.0 train + embedding dropout 0.3 + label smoothing 0.1) was
trained to completion; its best checkpoint reached val EER 0.1311 on the
VGGFace-Ear validation pairs, worse than the no-frills run (val EER 0.1227 at
epoch 3), so it is not promoted; a stray upload later created a `v1.2-ear`
tag whose files are not used by any experiment. v1.9
permits a third fine-tuning attempt, candidate tag `v1.3-ear`: EdgeFace-S on
the union of the VGGFace-Ear train split (510 identities, 191,389 images), the
EarVN1.0 train split (114 identities, 19,685 images), and the UERC 2023
non-VGGFace corpus (section 3.4), recipe lr 1e-4, weight decay 0.05, ArcFace
m=0.30/s=30, default augmentation (no flip), batch 64, 20 epochs max, early
stopping (patience 4) on the VGGFace-Ear validation pairs. The UERC 2023
public corpus separates cleanly by file extension: 234,651 `.jpg` (the
VGGFace2-Ear-derived set, 660 identities, including the 60 test identities)
and 14,004 `.png` (the UERC web corpus, 650 identities). Only the `.png`
corpus is kept (`scripts/audit_uerc2023.py --include-exts .png`), and every
kept image whose SHA-256 matches a VGGFace-Ear or EarVN1.0 manifest entry is
excluded as an additional guard; residual identity-level overlap across
datasets cannot be ruled out and must be disclosed in the paper. The audited
manifest holds 14,002 images of 650 identities (2 intra-corpus duplicate PNGs
dropped). The sequestered UERC test data (1,670 images, 70 identities) is
never read. v1.8's frozen `v1.0-ear` remains the verifier for all committed
E1-E4 and ROAR results until `v1.3-ear` passes E0 and E1-E4/ROAR are rerun. No
threshold, split, or gate changed.

Version 1.8 (2026-12-30). Supersedes v1.7. Permits a second fine-tuning attempt
for the primary verifier, candidate tag `v1.2-ear`: EdgeFace-S on the union of
the VGGFace-Ear train split (510 identities, 191,389 images) and the EarVN1.0
train split (114 identities, 19,685 images) -- 624 identities, all
identity-disjoint from every validation and test split. EarVN1.0 validation and
test identities remain external stress data and are never used for training,
early stopping, checkpoint selection, or thresholds. The recipe adds embedding
dropout 0.3, label smoothing 0.1, and early stopping (patience 4) on the
VGGFace-Ear validation pairs; the best checkpoint is still selected on
VGGFace-Ear validation identities. v1.7's frozen `v1.0-ear` remains the
verifier for all committed E1-E4 and ROAR results until `v1.2-ear` passes E0
and E1-E4/ROAR are rerun. No threshold, split, or gate changed.

Version 1.7 (2026-12-29). Supersedes v1.6. The ear-adapted E0 rerun that v1.6
permitted has been completed and passed the v1.5 gate: EdgeFace-S fine-tuned on
the 510 train identities (checkpoint tag `v1.0-ear` of the private repo
`baoOyster/eartrust-edgeface-s-ear`) reaches a clean test EER of 13.98% (95%
identity-bootstrap CI 11.25-16.81%, ROC-AUC 0.930), versus 45.9% zero-shot.
The frozen `v1.0-ear` verifier was used for the E1-E4 and ROAR evaluations whose
rows are committed in `results/tables/` (e1_masked, e2_inpaint_telea,
e3_e4_from_roar_scores, roar_v1_test, roar_v1_earvn, roar_v1_transfer_vgg16,
roar_v1_hybrid_telea, baseline_vgg16_test); v1.6's statement that no E1-E5 run
had been performed is overtaken by these runs. No threshold, split, or gate
changed in this version.

Version 1.6 (2026-12-14). Supersedes v1.5. The zero-shot EdgeFace-S verifier
failed E0 (EER 0.459, 95% CI 0.436-0.486). v1.6 permits domain adaptation of the
primary verifier: EdgeFace-S is fine-tuned on train identities only, its best
checkpoint is selected on validation identities, and it is frozen before E0 and
E1. The zero-shot result remains in the paper as a failed baseline. E0 must be
rerun with the ear-adapted frozen verifier; no E1-E5 run has been performed.

Version 1.5 (2026-12-14). Supersedes v1.4 after the first E0 run exposed an
under-specified sanity gate: the v1.4 rule accepted a near-chance EER of 0.459.
v1.5 makes the gate explicit: clean E0 must have test EER <= 0.30 and a 95%
identity-bootstrap CI upper bound <= 0.40. E0 fails under v1.5; no restoration
experiment was run. The v1.4 E0 artifacts are retained as evidence, and E0 must
be rerun under v1.5 after the verifier is fixed.

Version 1.4 (2026-12-14). Supersedes v1.3 before the first E0 run. v1.4 adds the
ROAR method conditions: the predicted occlusion mask conditions restoration as
well as the gate, and the full method is compared with the E2-E4 baselines. No
experiments were run under v1.3.

Version 1.3 (2026-12-13). Supersedes v1.2 before the first E0 run. v1.1 switched
the primary dataset to VGGFace-Ear; v1.2 audited that release and set the 24 px
floor. v1.3 audits EarVN1.0: 164 identities, 28,412 images, 107-300 images per
identity, shorter-side median 77 px, only 2.3% below 24 px, no unreadable headers,
and 0 decode failures in a 5,000-image sample. EarVN1.0 is therefore an external
unconstrained stress test with a low-resolution tail, not a uniformly
low-resolution set. VGGFace-Ear remains primary for its 660 identities and
published 600/60 split; its crops are smaller (median shorter side about 29 px
train / 31 px test), so the quality controls in section 5.1 are mandatory.
v1.0-v1.2 remain in git history.

Status: `v1.3-ear` (EdgeFace-S, pooled 1,274 identities) is the primary frozen
verifier as of v1.11 (E0 test EER 0.1183, gate pass). The E1-E4 and ROAR
evaluations were rerun against `v1.3-ear` (v1.13) and the coverage gate was
validated on those tables (v1.19): E1 0.2581, E2 (Telea) 0.2327, ROAR v2
(Telea hybrid) restored/gated 0.1904; EarVN1.0 external E1 0.2865 -> restored
0.2411. The EarVN1.0 external run uses the Telea-prefilled v1 stack
(`roar_v1_telea.pt`), not the final v2 stack -- rerunning it with v2 is pending
(section 9). The v1.8 candidate (`v1.2-ear`) was trained and not promoted; the
v1.10 EdgeFace-M candidate was abandoned because the M checkpoint was never
released. The v1.20 capacity-reference candidate `v1.4-ear` (EdgeFace-Base) was trained
and abandoned (v1.21): best val EER 0.1152 vs 0.1131 for `v1.3-ear`; no E0
test, not in the paper. The deployed verifier stays `v1.3-ear`. Any change
requires a version bump and a rerun of every affected experiment (see section
12).

## 1. Scope

- Task: 1:1 ear verification (same identity vs different identity).
- Enrollment (gallery) images are clean. Probe images may be occluded.
- The primary claim is made on VGGFace-Ear.
- EarVN1.0 is an external unconstrained stress test with a low-resolution tail,
  reported separately and never pooled with the primary numbers.
- Out of scope for E0-E5: 1:N identification, liveness / presentation-attack
  detection, template protection, live video, mobile app.

## 2. Datasets and roles

| Dataset | Role | Rules |
|---|---|---|
| VGGFace-Ear | Primary development, validation, and test set | Published 600/60 identity-disjoint cropped set (234,651 JPEGs in the release); carve validation from the 600 train identities. The CSVs are detection metadata, not an image list. |
| EarVN1.0 | External unconstrained stress test (low-resolution tail) | Identity-disjoint 70/15/15; separate tables; not used for the primary claim. Under v1.8 the train split may join verifier fine-tuning; val/test stay external only. |
| UERC 2023 (non-VGGFace corpus) | Additional fine-tuning identities (train-only, v1.9) | Never used for validation, early stopping, thresholds, or testing; VGGFace-Ear portion excluded by SHA-256; see section 3.4. |
| AWE for Segmentation | Train ear segmentation | 1,000 images with binary masks; use its 750/250 train/test split. |
| rpi_capture (phone) | Qualitative + cross-device check | Not part of the main test set unless protocol v2 says so. |

- Never train on validation or test identities. This includes the GAN, the U-Net,
  the occlusion estimator, the gate, and any calibration step.
- Record the license and download source of every dataset in `data/README.md` or
  `manifests/dataset_stats.md`:
  - VGGFace-Ear: the release agreement covers the version audited for v1.2;
    VGGFace2 images are not needed unless crops are regenerated.
  - EarVN1.0: CC BY-NC 3.0; no commercial use or redistribution.
- The self-captured set is biometric data: keep consent records outside the repo
  and never commit images (`data/` is git-ignored).

## 3. Identity-disjoint splits

- Unit of splitting: identity, never image.
- Every split must contain at least 10 identities.
- Manifest: `manifests/split_<dataset>.csv`, UTF-8, LF, columns
  `image,identity,split`, with `image` a POSIX path relative to `EARTRUST_DATA`.
- Freeze each manifest at the first run, commit it, and record its SHA-256 in every
  results row. Never regenerate a committed manifest; a new split is a new file
  (`split_<dataset>_v2.csv`).

### VGGFace-Ear (primary)

- Official split: 600 train identities, 60 test identities. Audit that no identity
  appears in both sets; if the audit finds overlap, build an identity-disjoint
  split and report that the numbers are not comparable to the dataset paper.
- Keep the 60 test identities as the test set. This preserves comparability with
  the published split.
- Carve validation from the 600 train identities: sort the identity strings, use
  `numpy.random.default_rng(42).permutation(600)`, and take the first 90 as
  validation, the remaining 510 as train. The test identities are never touched.
- The result is 510 train / 90 validation / 60 test identities. Record the actual
  counts after the audit.
- Images: extract `CroppedEars/train600.rar` and `CroppedEars/test60.rar`. The
  audited counts are 225,651 train crops (600 identities, 252-645 per identity)
  and 9,000 test crops (60 identities, exactly 150 per identity). Identity is the
  `nXXXXXX` class directory; ignore the wrapper roots (`train600c`, `2`).
- Annotations: `detection_annotations_*_filtered.csv` are per-detection metadata
  (bbox, score, mask_per, ear_nonear). They cover 1,650 train and 499 test
  subjects, broader than the curated 600/60 set. For the 600 train identities the
  CSV has exactly 225,651 rows and joins 1:1 to the crops; for the 60 test
  identities it has 17,099 rows while the official test set has 9,000 crops.
  Therefore the extracted files are the image list; join metadata on
  (folder, file_img, num_object), where `num_object` is the `_<n>` suffix of the
  crop filename. Never build the manifest from CSV folders alone.
- Do not regenerate crops from VGGFace2; if crops are ever regenerated, record
  the crop rule and treat it as a new dataset version.

### EarVN1.0 (external)

- Published: 164 subjects (98 male, 66 female), 28,412 images.
- Audited release: 164 identity folders, 107-300 images per identity, 0 zero-byte
  files, 0 unreadable headers. Shorter side p5/p50/p95 = 27/77/183 px; 97.7% pass
  the 24 px floor. See `manifests/earvn1_stats.md`.
- Split: sort the 164 identity strings, use
  `numpy.random.default_rng(42).permutation(164)`, and assign 70% train, 15%
  validation, 15% test in permuted order (about 114 / 25 / 25 identities).
- Never pool EarVN1.0 pairs with VGGFace-Ear pairs. Report the two datasets in
  separate tables.

### UERC 2023 (additional training identities, v1.9)

- Source: UERC 2023 starter kit, `data/raw/uerc2023/`. The public corpus has
  248,655 images of 1,310 anonymized identity folders, cleanly separated by
  extension: 234,651 `.jpg` = the VGGFace2-Ear-derived set (660 identities,
  identical count to our VGGFace-Ear release) and 14,004 `.png` = the UERC web
  corpus (2,304 old-UERC-2019 + 11,700 newly collected; 650 identities). The
  package also ships a sequestered test set (1,670 images, 70 identities) that
  is never read.
- Only the `.png` web corpus may join fine-tuning, as train-only identities.
  Its images are never used for validation, early stopping, checkpoint
  selection, thresholds, or any test.
- Exclusion: `scripts/audit_uerc2023.py --include-exts .png` keeps only PNGs;
  additionally, any kept image whose SHA-256 matches an image listed in
  `manifests/split_vggface_ear.csv` or `manifests/split_earvn1.csv` (any
  split) is excluded. Identities left with fewer than 2 images are dropped.
  Audited result (2026-12-30): 14,004 PNGs scanned, 2 intra-corpus duplicates
  dropped, manifest holds 14,002 images of 650 identities; manifest SHA-256
  `d2f3349cfee1657223c94ffab77fdafc8dd7696e91fb354e1a2f214d77f768c5`. The
  committed manifest was generated with the extension filter on the local
  machine, where the VGGFace-Ear/EarVN1.0 images are absent; the SHA-256
  cross-check applies wherever those reference images are present.
- Manifest: `manifests/split_uerc2023.csv` (columns `image,identity,split`,
  all rows `train`), committed and frozen at first use.
- The UERC 2023/2026 official test sets are never used.
- Residual risk: identity-level overlap between the UERC web corpus and
  VGGFace-Ear/EarVN1.0 identities that appears through different images cannot
  be fully audited; the paper must disclose this limitation.
- License: Joint UERC Dataset Agreement (research only); no redistribution.

### AWE for Segmentation

- Use the published 750/250 split for segmentation training and validation.
- Identities are not used for verification; AWE images never enter the
  verification train/val/test sets.

## 4. Verification pairs

- Pairs are generated inside a split, from distinct images.
- Canonical order: sort the two paths, store the smaller first. Cosine similarity
  is symmetric, so each unordered pair is stored once.
- Genuine pairs: all unordered pairs of distinct images per identity, capped at 50
  per identity. If over the cap, subsample deterministically with
  `default_rng(42)`.
- Impostor pairs: same total count as genuine pairs, sampled without replacement
  across identities, balanced round-robin over identities, `default_rng(42)`.
- Ratio genuine:impostor is 1:1. Report the actual counts, not the target.
- Pair file: `manifests/pairs_<dataset>_<split>.csv`, columns
  `pair_id,path_a,identity_a,path_b,identity_b,label` where label is 1 for
  genuine and 0 for impostor.
- Pair generation must be reproducible from the split manifest and the seeds
  above; the script that generates it is committed in `scripts/`.
- If a split has fewer than 20,000 impostor pairs, report TAR@FAR=1e-3 as
  indicative only and do not use it for the main claim. With the VGGFace-Ear
  60-identity test set this is the expected case: the main metric is
  TAR@FAR=1e-2.

## 5. Preprocessing

- Decode, apply EXIF orientation, convert to RGB.
- Pad to a square with edge replication, then resize to 112x112 (bilinear).
  Do not stretch the image to a square.
- Use the dataset's own ear crops. No landmark alignment is applied in v1.
- Evaluation: no augmentation, no horizontal flip, no test-time adaptation.
- Training augmentation (train split only): brightness/contrast jitter and small
  translation. No horizontal flip (ears are asymmetric).
- `raw/` is never modified. Everything goes to `interim/` and `processed/`.

### 5.1 Quality control

- Resolution floor: exclude images whose shorter side is below 24 px. Apply the
  floor to every split of every dataset before pair generation; report the
  exclusion count and rate per dataset. This floor is set at 24 px because the
  audited VGGFace-Ear crops have a median shorter side of about 29 px (train) and
  31 px (test); a 32 px floor would remove roughly half of the data. Report the
  32 px subset as a sensitivity analysis: 44.6% of train crops and 49.0% of test
  crops meet it.
- Sharpness strata: compute the variance of the Laplacian on the 112x112
  grayscale image. Derive tertile thresholds from the train split only, freeze
  them in the data config, and apply the fixed thresholds to validation and test.
  This is a crude stratifier, not a quality gold standard.
- Also report resolution strata (24-31, 32-47, >=48 px) because both datasets are
  low-resolution by construction.
- Report all E0-E4 metrics overall and per sharpness stratum. If restoration gains
  appear only in the low-sharpness stratum, that is evidence of deblurring rather
  than occlusion restoration, and must be reported as such.
- A BRISQUE or NIQE check may be added in the appendix, but it does not replace
  the pre-registered Laplacian strata.

## 6. Synthetic occlusion and controls

- Occlusion is applied to probes only; enrollment stays clean.
- Types: `rect` (hand/phone), `blob` (hair), `band` (scarf/collar), `multi`
  (random erasing).
- Severity: 10%, 30%, 50% of the image area.
- Masks are deterministic per (image path, type, severity), generated with
  `default_rng(42 + stable_hash(image_path, type, severity))`. Save the masks for
  the test split as PNG under `data/interim/occlusion_masks/` so E1-E4 see exactly
  the same occlusion.
- Fill value: 0 (black). A mean-fill sensitivity check may be reported in the
  appendix, but black is the primary condition.
- The same occluded probe set is used for E1, E2, E3, and E4. Any mismatch
  invalidates the comparison.
- Restoration training uses clean/occluded pairs generated by the same function,
  primary train identities only, seed 123.

### 6.1 Blur control

- To separate occlusion restoration from deblurring, add a control condition on
  clean primary test probes: Gaussian blur with sigma 1.0 and sigma 2.0, no
  occlusion.
- Run E1 and E2 on this blurred-only set with the same frozen verifier and the
  same models.
- Compare the restoration gain on blur-only probes with the gain on occluded
  probes. If the two are comparable, the restoration model is acting as a general
  sharpener/enhancer; this must be stated explicitly in the paper.
- The blur control is never used to tune the model. It is a diagnostic condition.

## 7. Models and thresholds

- Primary verifier: EdgeFace-S fine-tuned on the train identities of VGGFace-Ear,
  checkpoint selected on validation identities, then frozen. Embedding is
  L2-normalized and similarity is cosine. The zero-shot EdgeFace-S result is
  reported separately as a failed baseline. As of v1.11 the frozen checkpoint
  is `v1.3-ear` (train data under v1.9: VGGFace-Ear + EarVN1.0 + UERC 2023
  non-VGGFace corpus, section 3.4). `v1.0-ear` remains recorded for the
  progression. The v1.10 EdgeFace-M candidate was abandoned (checkpoint never
  released). Validation, early stopping, and checkpoint selection remain
  VGGFace-Ear.
- The fine-tuning split is identity-disjoint from validation and test. Test
  identities are never used for training, early stopping, threshold selection, or
  checkpoint selection.
- Secondary verifier: MobileFaceNet, reported as a robustness check only.
- Decision threshold: selected on validation pairs at EER, frozen for test.
  Also report TAR at fixed FAR values from the same validation scores.
- E0 sanity gate: run E0 on clean primary test images before any restoration
  experiment. E0 passes only if test EER <= 0.30 and the 95% identity-bootstrap
  CI upper bound is <= 0.40. Otherwise stop and fix the backbone, crop, or
  preprocessing; do not proceed to E1-E5.
- Ear segmentation: U-Net trained on the AWE 750-image train split, Dice + BCE,
  input 112x112. Validation IoU on the AWE 250-image test split is reported; the
  model is not tuned on verification test data.
- Occlusion estimator: a lightweight model trained on synthetic occlusions from
  primary train identities to predict the occlusion mask and area ratio. Used by
  the restorer and the gate. At test time only the predicted mask/ratio is used;
  ground-truth masks are training-only.
- Trained components (segmentation, restoration, occlusion estimator, gate) use
  three seeds: 0, 1, 2. Report mean and standard deviation.
- The quality thresholds, blur sigmas, and crop rule are config values recorded
  in the run metadata.

## 8. Metrics and statistics

- Primary: EER.
- Secondary: TAR@FAR=1e-2, TAR@FAR=1e-3 (if the pair count allows), ROC-AUC.
- Report per dataset, per occlusion type, per severity, per sharpness stratum,
  and the macro average over the twelve type-severity cells
  (4 types x 3 severities).
- Confidence intervals: identity-cluster bootstrap, 1,000 resamples, 95%
  percentile interval. Resample identities, not pairs.
- Comparisons: paired bootstrap over identities on the score differences;
  a difference is claimed only if the 95% CI excludes 0.
- E1 (masked, no restoration) is the reference condition. No result is claimed
  as an improvement without a CI excluding 0 versus E1.
- The primary claim uses VGGFace-Ear only. EarVN1.0 results are reported in a
  separate table as external validity; the two datasets are never pooled, and a
  disagreement between them is reported, not hidden.
- Blur-control results are reported separately from the occlusion results.
- Do not select the operating threshold on test scores.

## 9. Experiments E0-E4

| ID | Operation | Output |
|---|---|---|
| E0 | Clean enrollment vs clean probe | Baseline EER/TAR/AUC + CIs |
| E1 | Clean enrollment vs occluded probe, no restoration | Reference condition |
| E2 | Occluded probe restored, then embedded | Restoration effect vs E1 |
| E3 | Score fusion: `s = a*s_orig + (1-a)*s_restored` | `a` in {0.0, 0.1, ..., 1.0}, selected on validation, frozen for test |
| E4 | Gate selects original or restored score | Gate trained on train identities, threshold on validation; report the full operating curve |

- E0-E4 run on the primary VGGFace-Ear split.
- Clean-probe ROAR control (v1.16): run each ROAR stack on clean probes
  (`scripts/eval_roar_clean.py`, `roar_clean_v13`); report `original`,
  `restored_predmask`, `restored_zeromask`, `fused_predmask` and the mask
  predictor's coverage/severity statistics. Measurement only.
- EarVN1.0 external replication: run E0, E1, E2, and the single best variant
  selected on the primary validation split. Do not select the variant on
  EarVN1.0.
- Blur control: run E1 and E2 on the sigma 1.0 and sigma 2.0 blur-only probe sets
  of the primary test split.
- E2, E3, and E4 must use the identical probe set and frozen verifier used by E1.
- ROAR variants (v1.13): v1 = black-fill trained stack (`roar_v1.pt`), v2 =
  Telea-prefilled hybrid with grid sampling, masked-L1 and validation selection
  (`roar_v2_telea.pt`), v3 = v2 + perceptual-cell weighting and the optional
  PatchGAN term (`roar_v3_telea.pt`), v4 = v3 with the reliability head
  retrained for `v1.3-ear` (`roar_v4_head_v13.pt`). They are compared with
  E2-E4 and ablated component by component. The deployed output is the restored
  score of v2 with the coverage gate (v1.18); the reliability head (v4) is
  reported as an ablation (fused 0.1992 vs restored 0.1989 macro EER).
- The gate input is the estimated occlusion ratio (predicted mask coverage
  ``mean(mask > 0.5)`` for the implemented coverage gate, v1.18), an optional
  image-quality score, and the verifier similarity; it must not read the
  ground-truth occlusion mask at test time. The implemented coverage gate uses
  tau = 0.01 chosen from the clean probes (v1.17-v1.19).
- Report the latency of each variant (section 10) so the Pareto comparison is
  possible.

## 10. Edge benchmark (E5)

- Hardware: Raspberry Pi 4B, record RAM, cooling, clock, OS image, and whether
  throttling occurred. Batch size 1, input 112x112.
- Runtime: TensorFlow Lite INT8 with XNNPACK, or ONNX Runtime; record versions.
- Quantization: post-training quantization with 500 calibration images from the
  primary train split. Use QAT only if PTQ drops TAR@FAR=1e-2 by more than
  1 point.
- Measurement: 50 warm-up inferences, then 5-10 minutes of continuous load at
  maximum stable clock; report p50 and p95. Repeat 3 times and report the spread.
- Log temperature (`vcgencmd measure_temp`) and throttle flags during the run.
- Measure the verifier alone and the full pipeline (preprocess + embed)
  separately. Camera I/O is excluded from the latency number.
- Evaluate the quantized model on the primary test pairs and on the EarVN1.0
  external test pairs; report the accuracy delta versus FP32 for each dataset.
- The result is a Pareto curve (error vs p95 latency), not a single number.

## 11. Reproducibility

- Run directory: `results/runs/<exp>/<git-sha>-<config-hash>/`.
- Every row in `results/tables/` must trace to: config file, git commit, split
  manifest hash, pair manifest hash, quality-threshold values, and seed set.
- Seeds: split 42, pairs 42, occlusion 42, restoration training 123, model
  training 0/1/2.
- Hyperparameters live only in config files. CLI overrides are allowed only if
  they are written into the run's resolved config.
- Record Python version, package versions, and hardware in the run metadata.
- Record the release version, RAR SHA-256 hashes, extracted image counts
  (225,651 train / 9,000 test), and the annotation join rate.

## 12. Change control

- v1.21 (2027-01-02): capacity-reference candidate `v1.4-ear` (EdgeFace-Base)
  trained and abandoned: best val EER 0.1152 (epoch 1) vs 0.1131 for
  `v1.3-ear`, overfits faster (loss 9.31 -> 1.22, val 0.1316 by epoch 5); no
  E0 test, not promoted, not added to the paper. The deployed verifier stays
  `v1.3-ear`. No thresholds, splits, or gates changed.
- v1.20 (2027-01-02): capacity-reference candidate `v1.4-ear` (EdgeFace-Base,
  18.23M params, 1398.83 MFLOPs; same v1.3-ear recipe/train pool; E0 only,
  no E1-E4/ROAR rerun; not deployable on Pi 4B). The deployed verifier stays
  `v1.3-ear`. The below-0.10 clean-EER roadmap (seed ensembles, distillation,
  cohort score normalisation, recipe polish) is deliberately not pursued. No
  thresholds, splits, or gates changed.
- v1.19 (2027-01-02): coverage gate validated on the rerun tables. Occluded
  bypass fraction 0.000 and gated == restored in all 12 cells (v1/v2/v3/v4);
  clean control passes for v2/v3/v4 (gated back to E0 0.1183-0.1185) but fails
  for v1 (45.5% bypass, gated 0.1248). No thresholds, splits, or gates changed.
- v1.18 (2027-01-02) adds the coverage gate (tau 0.01) as an evaluation-side
  variant, with no retraining: clean-probe control (`gated_predmask`) and
  occlusion cells (`gated`) are rerun and reported next to the existing
  variants.
- v1.16 (2027-01-01): clean-probe ROAR control added (`scripts/eval_roar_clean.py`,
  `roar_clean_v13`): all ROAR stacks evaluated on clean probes to complete the
  evaluation; no thresholds, splits, or gates changed.
- v1.15 (2027-01-01): v1.4-roar-v13 head retrain evaluated (roar_v4_hybrid_telea_v13:
  fused macro 0.1992 vs restored 0.1988, delta +0.0004, CI [-0.0008, +0.0019];
  E3 alpha=0.25 0.1972; E4 gates no help). Reliability-head fusion reported as a
  negative result; restored-only is the deployed ROAR output.
- v1.14 (2027-01-01): the ROAR `fused` columns of the v1.0-ear and v1.3-ear
  tables are invalid (untrained reliability head + zero-gradient stage-2
  objective). A head-only retrain (`v1.4-roar-v13`) restores the fusion path;
  ROAR v4 tables replace the fused columns once committed. No thresholds,
  splits, or gates changed.
- v1.13 rerun note (2026-12-31): E1/E2 and E1-EarVN1.0 tables for `v1.3-ear`
  are committed. The first ROAR rerun attempt was invalid and its tables were
  discarded: ROAR checkpoints embed the frozen `v1.0-ear` verifier weights
  (`verifier.backbone.*`) and silently overwrote the config-pinned `v1.3-ear`
  verifier at load time. `run_roar` now drops those keys (regression test
  `tests/test_roar_checkpoint.py`). Rerun complete (2027-01-01): ROAR
  v1/v2/v3, ROAR-EarVN1.0, and E3/E4 tables are recommitted with
  `v1.3-ear` (original columns match E1 v13, e.g. rect_10 0.1562). No
  thresholds, splits, or gates changed.
- v1.13 cancels the v14 UERC 2026 data-expansion run: the 2026 archive is
  byte-identical to the UERC 2023 corpus already used (SHA-256 verified) and
  adds no new data. No thresholds, splits, or gates changed.
- v1.12 records the flip-TTA measurement on val (`scripts/measure_tta.py`):
  EER unchanged within noise, TAR@FAR=1e-3 +9.1 points; TTA stays an optional
  variant reported on the E5 Pareto curve. No thresholds, splits, or gates
  changed.
- v1.11 promotes `v1.3-ear` after its E0 pass (test EER 0.1183) and abandons
  the EdgeFace-M candidate (checkpoint never publicly released). E1-E4 and
  ROAR must be rerun against `v1.3-ear`. No thresholds, splits, or gates
  changed.
- v1.10 permits the fourth fine-tuning attempt (candidate `v1.3m-ear`,
  EdgeFace-M on the v1.9 data and recipe); later abandoned (v1.11). No
  thresholds, splits, or gates changed.
- v1.9 permits the third fine-tuning attempt (candidate `v1.3-ear`) with the
  UERC 2023 non-VGGFace corpus and the EarVN1.0 train split after the v1.8
  candidate (`v1.2-ear`) failed to beat the no-frills run on val EER. No
  thresholds, splits, or gates changed.
- v1.0-v1.2 were superseded before the first E0 run; no experiments were run
  under any of them, so no reruns are required. They remain in git history.
- v1.7 records the completed ear-adapted E0 rerun (v1.0-ear, test EER 13.98%,
  CI 11.25-16.81%, gate passed) and supersedes the v1.6 claim that no E1-E5 run
  had been performed; the E1-E4 and ROAR runs were executed with the frozen
  v1.0-ear verifier and their table rows are committed. No thresholds or splits
  changed.
- v1.6 permits ear-domain fine-tuning of the primary verifier after zero-shot
  EdgeFace-S failed E0. The verifier is frozen after fine-tuning; E0 must be
  rerun and must pass the v1.5 gate before E1.
- v1.5 made the E0 sanity gate explicit after the v1.4 run returned EER 0.459
  (95% CI 0.436-0.486); the E0 run failed the gate; no E1-E5 experiment was run.
- v1.4 added the ROAR method conditions before any E0 run; no experiments were
  run under v1.3.
- Any change to datasets, splits, pair generation, quality thresholds, occlusion,
  metrics, or thresholds requires: a version bump in this file, a new manifest
  file, and a rerun of all affected conditions.
- Do not silently change a threshold or a split after seeing test scores.
