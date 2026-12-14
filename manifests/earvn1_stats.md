# EarVN1.0 extraction audit

Date: 2026-12-13
Source: `data/raw/earvn1/EarVN1.0 dataset/`
Release: Mendeley Data v4 (`10.17632/yws3v3mwx3.4`), license CC BY-NC 3.0.

## Structure

- `Description.txt`
- `Images/<NNN.Name>/<NNN> (k).jpg`

Identity is the directory name, e.g. `001.ALI_HD`. Raw filenames contain spaces
and parentheses (`001 (1).jpg`). Do not rename them; quote paths in CSV and use
`csv` modules, not naive comma splitting.

## Counts

| Item | Value |
|---|---:|
| Identity directories | 164 |
| JPEG files | 28,412 |
| Non-image files | 1 (`Description.txt`) |
| Zero-byte files | 0 |
| Images per identity | 107-300 |
| Total bytes | 138,821,078 |

## Resolution

Measured on all 28,412 JPEGs:

| Shorter side | Value |
|---|---:|
| p5 | 27 px |
| p25 | 46 px |
| p50 | 77 px |
| p75 | 122 px |
| p95 | 183 px |
| Min / max | 13 / 472 px |

Share passing the protocol floor:

| Threshold | Share |
|---|---:|
| >= 16 px | 100.0% |
| >= 20 px | 99.4% |
| >= 24 px | 97.7% |
| >= 32 px | 90.6% |
| >= 48 px | 73.5% |
| >= 64 px | 59.6% |

Conclusion: EarVN1.0 has a low-resolution tail, not a uniformly low-resolution
distribution. The 24 px floor removes only 2.3% of the images.

## Integrity

- All 28,412 JPEG headers opened successfully: 0 unreadable.
- `PIL.Image.verify` on a random sample of 5,000 images: 0 failures.
- 0 zero-byte files.
- Filenames are ASCII; identity directory names are ASCII.

## Caveat

Resolution is not sharpness. A high-resolution image can still be motion-blurred
or soft. The protocol measures sharpness separately with the variance of the
Laplacian and reports per-stratum results; do not treat the resolution numbers
above as a quality verdict.
