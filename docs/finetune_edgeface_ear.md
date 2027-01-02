# Fine-tune EdgeFace-S for ear verification

This guide covers adapting the face-pretrained EdgeFace-S checkpoint to
VGGFace-Ear identities before E0. The zero-shot EdgeFace-S baseline failed E0
(EER 0.459), so the verifier must be ear-adapted, frozen, and re-evaluated under
the protocol in [`docs/protocol.md`](protocol.md).

## 0. Current promoted verifier: `v1.3-ear`

The tables in this repo are produced with the frozen **`v1.3-ear`** checkpoint
(`edgeface_s_gamma_05_ear_v13.pt`, tag `v1.3-ear` on
`baoOyster/eartrust-edgeface-s-ear`). It is EdgeFace-S fine-tuned with the v1.9
recipe (protocol v1.9/v1.11):

| | `v1.0-ear` (first verifier) | `v1.3-ear` (promoted, current) |
|---|---|---|
| Train identities | 510 VGGFace-Ear | 1,274 = 510 VGGFace-Ear + 114 EarVN1.0 + 650 UERC 2023 web |
| Train images | 191,389 | 225,076 (UERC 2023 audit: 14,002 PNG) |
| Epochs | 12 | 20 max, early stopping patience 4 (val EER) |
| lr / weight decay | 1e-4 / 0.05 | 1e-4 / 0.05 |
| Augmentation | affine + color jitter, no flip | same |
| Validation | 90 VGGFace-Ear identities (34,262 images) | same (early-stop + checkpoint on val EER) |
| Test E0 | 13.98% (CI 11.25-16.81%) | **11.83%** (CI 9.88-14.05%, ROC-AUC 0.9485) |

Run it with `configs/train/finetune_edgeface_ear_v13.yaml` (train) and
`configs/exp/e0_clean_finetuned_v13.yaml` (E0), or the Colab notebook
`notebooks/31_finetune_edgeface_ear_v13.ipynb`. The `v1.3-ear` train requires
`manifests/split_uerc2023.csv` (committed, audited by `scripts/audit_uerc2023.py`;
see protocol section 3.4) and the EarVN1.0 archive. The remaining sections of
this guide describe the original **`v1.0-ear`** workflow, which is still the
template for a new verifier; the v1.3 differences are the train pool, the 20
epoch cap with early stopping, and the v13 config/notebook names.

## 1. What is trained

- Backbone: EdgeFace-S (`edgeface_s_gamma_05`), initialized from the upstream
  Hugging Face checkpoint.
- Head: ArcFace (`margin=0.30`, `scale=30.0`).
- Train split: 510 identities, 191,389 images.
- Validation split: 90 identities, 34,262 images, used only for checkpoint and
  threshold selection.
- Test split: 60 identities, 9,000 images. Never read by the fine-tuning script.
- Input: 112x112 RGB, RGB `[0, 1]` converted to `[-1, 1]` inside the model.
- Augmentation: mild affine and color jitter; no horizontal flip.

The split is defined by `manifests/split_vggface_ear.csv`; files are not moved
into separate folders.

## 2. Configuration

First-verifier config (`v1.0-ear`): `configs/train/finetune_edgeface_ear.yaml`
(the promoted `v1.3-ear` uses `configs/train/finetune_edgeface_ear_v13.yaml`,
which adds `extra_train_manifests`, `early_stopping_patience: 4` and
`train_transform: default`).

Important fields:

```yaml
model:
  variant: edgeface_s_gamma_05
  checkpoint: null          # download upstream EdgeFace-S from Hugging Face
  embedding_dim: 512
  input_size: 112
training:
  epochs: 12
  batch_size: 32            # notebook overrides to 64 on Colab
  lr: 0.0001
  weight_decay: 0.05
  num_workers: 4            # notebook overrides to 2 on Colab
  amp: true
  seed: 42
arcface:
  margin: 0.30
  scale: 30.0
validation:
  every: 1
  batch_size: 64
```

Set `checkpoint` to a local path only for a fully offline local run.

## 3. Prepare the data archive

From the project root on the local machine:

```bash
tar -cf ear_vggface.tar -C data raw/vggface_ear
```

The archive must contain the prefix `raw/vggface_ear/...`; the manifests resolve
paths relative to `EARTRUST_DATA`. Upload `ear_vggface.tar` to:

```text
My Drive/eartrust/ear_vggface.tar
```

Do not upload the data to GitHub or Hugging Face.

### Team workflow: use each member's own MyDrive

For a small team, avoid shared-write Drive permissions. Share only the archive
with Viewer access and let each member work in their own Drive:

1. The owner shares the `ear_vggface.tar` link read-only.
2. Each member copies it into their own Drive:
   ```text
   My Drive/eartrust/ear_vggface.tar
   ```
   Use **Make a copy** (duplicates the 1.5 GB archive and counts against the
   member's quota) or download it locally and upload it to their own Drive.
   Avoid relying on a shortcut to another person's file.
3. Each member runs Colab with their own path:
   ```text
   /content/drive/MyDrive/eartrust/ear_vggface.tar
   ```
   Runs stay in that member's own `MyDrive/eartrust/runs/...`; there is no
   shared writable folder to coordinate.
4. When someone improves validation EER, they send the best artifact to the
   model owner (or upload it if they are a repo collaborator):
   - `best_backbone.pt` → `edgeface_s_gamma_05_ear.pt`;
   - `metrics.json`;
   - `training_config.json`;
   - short note with validation EER, config hash, and commit.
5. The model owner uploads the winning checkpoint to the private Hugging Face
   repo with a tag (for example `v1.1-ear-bao`), updates the model card, and
   announces the revision.
6. Teammates update `checkpoint_revision` in
   `configs/exp/e0_clean_finetuned.yaml`, pull the checkpoint from HF, and
   rerun E0 locally. Keep old tags so results remain reproducible.

Do not share or merge entire `runs/` folders. Only the selected best checkpoint
and its metadata cross between members.

## 4. Local smoke test

Use a tiny subset to verify the pipeline. This is not a real training run.

```bash
conda activate research
python -m eartrust.train.finetune_verifier \
  --config configs/train/finetune_edgeface_ear.yaml \
  --limit 64 --val-limit 200 --epochs 1 \
  --batch-size 4 --num-workers 0 --device cuda \
  --output-dir artifacts/finetune_smoke
```

Expected artifacts:

```text
artifacts/finetune_smoke/
├─ best_backbone.pt
├─ last_state.pt
├─ metrics.json
└─ training_config.json
```

`best_backbone.pt` must load through `EdgeFaceVerifier.from_pretrained(
"edgeface_s_gamma_05", checkpoint=".../best_backbone.pt")`.

## 5. Full fine-tune on Colab

Open `notebooks/30_finetune_verifier.ipynb` on Colab, select a GPU runtime
(T4/L4/A100), and run:

1. Mount Drive.
2. Clone `https://github.com/baoOyster/ROAR.git`.
3. Install dependencies with `pip install -e ".[dev,train,analysis]"`.
   Do not run `make setup-cuda` on Colab.
4. Extract the archive and set `EARTRUST_DATA`:

   ```bash
   !mkdir -p /content/data
   !tar -xf /content/drive/MyDrive/eartrust/ear_vggface.tar -C /content/data
   %env EARTRUST_DATA=/content/data
   ```

   If the archive has entries starting with `VGGFace-Ear Dataset Annotations/`
   instead of `raw/vggface_ear/`, extract into
   `/content/data/raw/vggface_ear` instead.

5. Verify the expected file exists:

   ```bash
   !test -f "/content/data/raw/vggface_ear/VGGFace-Ear Dataset Annotations/CroppedEars/train600c/n000111/0131_01_0.jpg" \
     && echo FOUND || echo MISSING
   ```

6. Run full fine-tuning:

   ```bash
   python -m eartrust.train.finetune_verifier \
     --config configs/train/finetune_edgeface_ear.yaml \
     --batch-size 64 --num-workers 2 --device cuda \
     --output-dir /content/drive/MyDrive/eartrust/runs/finetune_edgeface_ear
   ```

   Do not pass `--limit` for the full run.

The script saves `last_state.pt` every epoch to the Drive output directory and
saves `best_backbone.pt` whenever validation EER improves.

## 6. Resume after a Colab disconnect

Re-run setup, then continue from the last saved epoch:

```bash
python -m eartrust.train.finetune_verifier \
  --config configs/train/finetune_edgeface_ear.yaml \
  --batch-size 64 --num-workers 2 --device cuda \
  --output-dir /content/drive/MyDrive/eartrust/runs/finetune_edgeface_ear \
  --resume /content/drive/MyDrive/eartrust/runs/finetune_edgeface_ear/last_state.pt
```

Do not change the architecture, identity mapping, or class count between resume
runs. Progress inside the current epoch is lost; completed epochs are preserved.

## 7. Upload the frozen verifier to Hugging Face

Create/login with a Hugging Face token stored as the Colab Secret `HF_TOKEN`.
The model repository is private:

```text
baoOyster/eartrust-edgeface-s-ear
```

Stage only the frozen best backbone and metadata:

```python
import shutil
from pathlib import Path

run_dir = Path('/content/drive/MyDrive/eartrust/runs/finetune_edgeface_ear')
stage = Path('/content/hf_upload/edgeface-s-ear')
stage.mkdir(parents=True, exist_ok=True)
shutil.copy2(run_dir / 'best_backbone.pt', stage / 'edgeface_s_gamma_05_ear.pt')
shutil.copy2(run_dir / 'metrics.json', stage / 'metrics.json')
shutil.copy2(run_dir / 'training_config.json', stage / 'training_config.json')
```

Then upload with `HfApi.upload_folder` to
`baoOyster/eartrust-edgeface-s-ear`. Do not upload `last_state.pt` or data.

Create a tag (the current promoted one is `v1.3-ear`; the first verifier used
`v1.0-ear`) and set the revision and file in the E0 config
(`configs/exp/e0_clean_finetuned.yaml` for v1.0; `configs/exp/e0_clean_finetuned_v13.yaml`
for v1.3):

```yaml
checkpoint_repo: baoOyster/eartrust-edgeface-s-ear
checkpoint_file: edgeface_s_gamma_05_ear.pt        # v1.3-ear uses edgeface_s_gamma_05_ear_v13.pt
checkpoint_revision: v1.0-ear                      # v1.3-ear for the promoted checkpoint
```

## 8. Re-run E0 locally

```bash
hf auth login
python -m eartrust.eval.run_e0 --config configs/exp/e0_clean_finetuned_v13.yaml
# (first-verifier E0: configs/exp/e0_clean_finetuned.yaml)
```

E0 passes only if test EER is at most 0.30 and the 95% identity-bootstrap CI
upper bound is at most 0.40. Do not proceed to E1 or ROAR training unless E0
passes.

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError: .../raw/vggface_ear/...` | `EARTRUST_DATA` points to the wrong directory, or the tar was not extracted. Use Option C and verify the test file above. |
| `tar` extracts a different top-level path | Inspect with `tar -tf ear_vggface.tar \| head`; extract into `/content/data` or `/content/data/raw/vggface_ear` accordingly. |
| HF 401 or private repo error | Run `huggingface_hub.login(token=userdata.get("HF_TOKEN"))` in Colab; locally run `hf auth login`. |
| Unauthenticated HF Hub warning | Not fatal; adding `HF_TOKEN` raises rate limits. |
| CUDA OOM | Reduce `--batch-size` to 32 or 16; keep AMP enabled. |
| Resume fails after changing data | Restore the original class count and split; do not resume across a changed identity mapping. |
| E0 gate fails | The verifier still lacks ear identity signal; do not start E1/ROAR. Inspect validation EER and per-identity behavior first. |

## 10. Licensing and data handling

- EdgeFace upstream is CC-BY-NC-SA-4.0; derivatives must document this.
- VGGFace-Ear and EarVN1.0 have their own licenses; do not redistribute raw data.
- The self-captured phone set is biometric data; keep it private and collect
  consent.
- The Hugging Face model repo stays private until the team decides otherwise.
