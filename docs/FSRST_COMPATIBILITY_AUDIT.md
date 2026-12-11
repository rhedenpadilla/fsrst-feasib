# FSRST Compatibility Audit

This audit documents the findings from inspecting the official [varun-jois/FSRST](https://github.com/varun-jois/FSRST) repository (`external/FSRST/`) prior to implementing the backend adapter.

## 1. Repository Structure & License

- Key inspected files: `configs/sr.yaml`, `inference.py`, `models/FSRST.py`, `models/STAlign.py`, `models/basicblock.py`, `data/RefDataset.py`, `utils/utils.py`, and `README.md`.
- **License Note:** The cloned repository does not contain a `LICENSE` file. All original files remain unmodified inside `external/FSRST/` and are properly attributed to Jois et al. (ACCV 2024).

## 2. Official Model Configuration (`configs/sr.yaml`)

- `model_name`: `FSRST`
- `nc`: `64` (feature channels)
- `uf`: `4` (upscale factor)
- `lr`: `32` (low-resolution input spatial size: `32 x 32`)
- Derived high-resolution output/reference size: `lr * uf = 128 x 128`

## 3. Preprocessing Pipeline Differences

| Aspect | Official `RefDatasetSR` (`data/RefDataset.py`) | Custom Still-Image Pipeline (`src/core/fsrst/preprocessing.py`) |
| :--- | :--- | :--- |
| **Target Input** | Loads a `hr` image, resizes to `128x128` (`BICUBIC`), then downsamples to `32x32` (`BICUBIC`), then `ToTensor()`. | Takes user's manual Target facial ROI crop, resizes directly to `32x32` (`BICUBIC`), then `ToTensor()` -> `(1, 3, 32, 32)` RGB in `[0, 1]`. |
| **Reference Input** | Loads `1.png`, `2.png`, `3.png` from `rf/<name>/`, resizes each to `128x128` (`BICUBIC`), converts to `'YCbCr'`, extracts `'Y'` channel, then `ToTensor()`. | Takes user's manual Reference facial ROI crop(s), resizes each to `128x128` (`BICUBIC`), converts to `'YCbCr'`, extracts `'Y'` channel, then `ToTensor()` -> `(1, 1, 128, 128)` in `[0, 1]`. |

## 4. Three-Reference vs. Single-Reference Compatibility

In `external/FSRST/models/FSRST.py`, `FeatureAggregationExp.forward(self, lq_f, refs_a)` executes:

```python
rcount = len(refs_a)
...
smax = (refs_sub.neg().exp()) / (refs_sub.neg().exp().sum(dim=1, keepdim=True) + 1e-9)
refs_a = torch.cat(refs_a, 1)
refs_a = refs_a.mul(smax.repeat_interleave(rcount, dim=1))
refs_a = sum(refs_a.tensor_split(rcount, dim=1))
return refs_a + lq_f
```

- **Mode 1 (`three_ref`, Official):** `rcount = 3`. `smax` has 3 channels, `smax.repeat_interleave(3, dim=1)` has 9 channels, matching `torch.cat(refs_a, 1)` (`3 * 3 = 9` channels because `FeatureExtractor` outputs `out_nc = 3`).
- **Mode 2 (`single_ref_experimental`, Experimental):** `rcount = 1`. `smax` has 1 channel, `smax.repeat_interleave(1, dim=1)` has 1 channel, and `refs_a` has 3 channels. PyTorch **broadcasts** `(1, 1, 32, 32)` across `(1, 3, 32, 32)` without error! However, `smax` evaluates to `~1.0` everywhere, bypassing multi-reference distance weighting. Therefore, 1-reference mode is supported via `src/core/fsrst/fsrst_adapter.py` and explicitly labeled **EXPERIMENTAL**. (Note: `rcount = 2` would fail with a channel mismatch `6 != 4`.)

## 5. Checkpoint Format & Availability

- `external/FSRST/inference.py` wraps `FSRST` in `nn.DataParallel(Net(**mdl))` before loading weights, meaning official checkpoints typically contain `module.`-prefixed keys.
- `src/core/fsrst/model_loader.py` strips `module.` prefixes automatically and enforces `strict=True` loading.
- **Availability Blocker:** `external/FSRST` does **not** include any pretrained `.pth` checkpoint files. The application never fabricates random weights; FSRST inference remains blocked until the user supplies a valid `.pth` checkpoint.
