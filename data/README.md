# data/

This directory is **git-ignored** (except this README). All images live here.

## Required layout

```
data/
├─ raw/
│  ├─ earvn1/          # original EarVN1.0 images, download structure preserved (1 folder = 1 ID)
│  ├─ vggface_ear/     # 234,651 extracted cropped ear JPEGs (from train600.rar/test60.rar, archives removed after extraction) + detection CSVs
│  └─ rpi_capture/     # self-collected, currently empty; record model/distance/lighting when capture starts
├─ interim/
│  └─ occlusion_masks/ # frozen mask bank (12 cells, seed 42). Deterministic: deletable, regenerates identical,
│                      # but E1-E4 runs must reuse the same masks. Cache, not disposable scratch.
├─ processed/          # OPTIONAL: normalized shards for the dataloader (112x112). Not used yet;
│                      # current runs read JPEGs directly. Only add if I/O becomes a bottleneck.
└─ annotations/        # MANUAL LABELS + guideline - MUST be committed, see note below (empty: project uses automatic manifests, no manual labels)
```

## Rules

1. `raw/` is **read-only**. Never overwrite or edit originals. All transforms go to
   `interim/` and then `processed/`.
2. `interim/` and `processed/` must be **100% reproducible** from `raw/` + scripts.
   If deleting them cannot be rebuilt, something is wrong.
3. `annotations/` is the most expensive asset (irreplaceable human labor), so **do not**
   leave it inside git-ignored `data/` - move it to `docs/annotations/` or add an
   exception in `.gitignore` before labeling starts.
4. Never rename files in `raw/`: manifests point to the original filenames.

## Technical notes

- Keep EarVN1.0 under `raw/earvn1/`; recount IDs and total images, then record them in
  `manifests/earvn1_stats.md`. Published: 164 subjects (98 male, 66 female), 28,412
  images; the "98" figure is the male count, not the number of subjects. Audited:
  107-300 images per identity, shorter side p5/p50/p95 = 27/77/183 px, 97.7% pass
  the 24 px floor. Raw filenames contain spaces and parentheses (`001 (1).jpg`);
  do not rename them, and read the manifests with a CSV parser, not by splitting
  on commas or spaces.
- VGGFace-Ear: the downloaded release includes the cropped ears, not only
  annotations: 225,651 train crops (600 subjects) + 9,000 test crops (60 subjects,
  150 each) = 234,651 JPEGs in `CroppedEars/*.rar`; extract before use. The
  detection CSVs cover more subjects (1,650 train / 499 test) than the curated
  600/60 set. Train rows for the 600 subjects join 1:1 to the crops; test rows for
  the 60 subjects are 17,099 while the official test set is 9,000. Build manifests
  from the extracted files and join metadata on
  (folder, file_img, num_object); the `_<n>` suffix of the crop filename is
  `num_object`.
- VGGFace-Ear crops are small: median shorter side about 29 px (train) and 31 px
  (test); 44.6% / 49.0% meet a 32 px floor. Record the quality strata before
  training; do not describe this dataset as high-resolution.
- Extraction audit, archive hashes, and join results:
  `manifests/vggface_ear_stats.md`.
- 234k small JPEGs on NTFS/Windows can starve the dataloader on I/O during full
  training runs. Current evaluation runs (E0-E4, ROAR) read JPEGs directly and are
  fine; only consider WebDataset tar or LMDB shards under `processed/` if a future
  training run shows I/O bottlenecks. Not done yet, not required for the paper.
