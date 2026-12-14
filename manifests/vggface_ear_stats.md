# VGGFace-Ear extraction audit

Date: 2026-12-13
Source: `data/raw/vggface_ear/VGGFace-Ear Dataset Annotations/CroppedEars/`

## Archives

| Archive | Size (bytes) | MD5 | SHA-256 |
|---|---:|---|---|
| `train600.rar` | 280,457,633 | `39b2139fde3510f6b55de22e5d381313` | `c4e80f4d4023c2a96025b39d12f7e4fb66b62c1601d8baea6b4c2774fe682637` |
| `test60.rar` | 10,701,581 | `b8f7011f9e1fdc18e1c0f1453e548d53` | `a738e5843c0cb93a8cd31ab362e29562aa68fd4da4b4f48042ecbf008596b5d0` |

Extracted in place:

- Train: `CroppedEars/train600c/nXXXXXX/*.jpg`
- Test: `CroppedEars/2/nXXXXXX/*.jpg`

The wrapper roots `train600c` and `2` are not identities. Identity is the
`nXXXXXX` directory.

## Counts

| Split | Identities | JPEGs | Per-identity |
|---|---:|---:|---|
| Train | 600 | 225,651 | 252-645 |
| Test | 60 | 9,000 | 150 each |
| Total | 660 | 234,651 | |

- All 660 identity directories match `^n[0-9]{6}$`.
- 0 zero-byte files.
- Extracted bytes: 304,331,103. Sum of uncompressed archive sizes:
  293,052,177 + 11,278,926 = 304,331,103. Exact match.
- 0 duplicate crop keys within each split.

## Annotation join

CSV files: `detection_annotations_train_filtered.csv` and
`detection_annotations_test_filtered.csv`.

| Split | CSV folders | Rows for the 660 set | Join result |
|---|---:|---:|---|
| Train | 1,650 | 225,651 unique | 1:1 with the crops; 0 missing |
| Test | 499 | 17,099 unique | 8 crops without a CSV row |

- The CSVs cover many more subjects than the curated 600/60 set. Never build a
  manifest from CSV folders alone.
- Join key: `(folder, file_img, num_object)`. Crop filename
  `<file_img stem>_<num_object>.jpg`, e.g. `0007_01_0.jpg` maps to
  `file_img=0007_01.jpg`, `num_object=0`.
- The 8 unjoined test crops all belong to `n002267` and have a shorter side of
  15-16 px. They are excluded by the 24 px resolution floor in the protocol.

## Resolution

Test split, measured on the extracted JPEGs:

- Shorter side p5 / p50 / p95: 18 / 31 / 69 px.
- >= 24 px: 76.3%.
- >= 32 px: 49.0%.

Train split, from the bbox `height`/`width` columns of the annotation CSV for
the 600 identities:

- Shorter side p5 / p25 / p50 / p75 / p95: 16 / 21 / 29 / 42 / 69 px.
- >= 24 px: 67.9%.
- >= 32 px: 44.6%.

Conclusion: the dataset is large, not sharp. Use the protocol's 24 px floor,
sharpness strata, resolution strata, and blur-only control.

## Integrity checks performed

- File count and per-identity counts.
- Byte sum against the archives' uncompressed sizes.
- Zero-byte scan.
- Full JPEG decode (`PIL.Image.verify`) on all 9,000 test crops and a random
  sample of 5,000 train crops: 0 failures.
- `7z t` CRC test on both archives: exit 0.
- CSV join on all extracted crops.

The RAR archives were retained at audit time. Their SHA-256 values above are the
provenance record if they are moved or deleted later.

## Backup and local deletion

- Target: private Google Drive. The share link is not recorded in this repository.
- Back up the two RARs and the two annotation CSVs (about 58 MB total). The
  1.1 GB `Model_VGGEar/vggear.h5` is optional.
- Do not upload the 234,651 extracted crops; they are reproducible from the RARs.
- Verify the uploaded copy before deleting the local RARs: re-download and compare
  SHA-256, or use `rclone check` (Google Drive exposes MD5, so the MD5 values
  above are the reference). A size-only check is not sufficient.
- Only then delete the local RARs and record the deletion date here.
- Keep the Drive folder private: the VGGFace-Ear release agreement governs
  redistribution.
- Status at audit time: local archives retained; no deletion performed.
