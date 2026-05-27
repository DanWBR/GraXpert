# Polaris FP16 / INT8 patch branch

Branch: `polaris/fp16-int8-quantized-models`

## Why this branch exists

Upstream GraXpert ships alternate-precision model variants
(`*-fp16/`, `*-int8/`) but the Python CLI cannot load them. Three
independent bugs prevent it:

1. **Version parser crashes on suffixed dirs.** `list_local_versions`
   uses `re.search(r"\d\.\d\.\d", f)`, an unanchored regex, so
   `2.0.0-fp16` matches as a "version". Then
   `packaging.version.parse("2.0.0-fp16")` raises `InvalidVersion`
   inside `sorted(...)` in `collect_available_versions`. The
   exception is caught but the entire local model list collapses
   to empty for that pipeline. End user sees stack traces in the
   log and no models available.

2. **All three inference pipelines hardcode `np.float32` input.**
   `background_extraction.py`, `denoising.py`, and `deconvolution.py`
   build their input tensors as `np.float32` with no dtype probe.
   FP16 models error with `tensor(float16), got: tensor(float)`.

3. **Deconvolution input dict is selected by path string match.**
   `if type == "Obj" and "1.0.0" in ai_path:` decides between two
   different input schemas (`{sigma, strenght}` vs `{params}`). Any
   dir rename (to work around bug 1) breaks this and feeds the model
   the wrong dict.

## What this branch changes

### `graxpert/ai_model_handling.py`

- `list_local_versions` skips dirs whose name does not parse as
  PEP 440. `2.0.0-fp16` is silently ignored (debug log) instead of
  poisoning the global sort. Still requires a `\d+\.\d+\.\d+`
  shape to avoid grabbing accidental dirs like `tmp/`.
- `list_remote_versions` short-circuits on empty/invalid bucket
  names, downgrades `ValueError` (invalid bucket) to debug-level
  log, and fixes the `finally: return versions` bug that would
  `UnboundLocalError` if the iterator failed before `versions = []`.

### `graxpert/background_extraction.py`

- Probes `session.get_inputs()[0].type` and casts the numpy input
  to `np.float16` when the model declares half precision. Casts
  output back to `np.float32` so the `(background / 0.04 * mad +
  median)` math downstream stays in single precision.

### `graxpert/denoising.py`

- Same dtype-aware cast pattern around `session.run`. Output cast
  back to float32 before the per-tile blend math.

### `graxpert/deconvolution.py`

- Same dtype-aware cast, applied to `input_tiles`, `sigma`,
  `strenght_p`, and `conds` together (decon has multiple input
  tensors that all need to match the model precision).
- **Replaces the path-string-match input-dict selector** with a
  model-introspection one. Instead of `if "1.0.0" in ai_path`, the
  code now does `if "sigma" in session.get_inputs() and "strenght"
  in session.get_inputs()`. More robust against renamed dirs and
  against new model versions that share the older schema.

## Testing on a Raspberry Pi 5 (the target setup)

```bash
# Pi venv is at ~/GraXpert/graxpert. Pull this branch in.
cd ~/GraXpert
git fetch origin
git checkout polaris/fp16-int8-quantized-models

# Drop FP16 models into ~/.local/share/GraXpert/{*-ai-models}/
# under regular semver dirs (no -fp16 suffix needed anymore, but
# you can leave them suffixed too; the parser just skips them
# now and uses whatever clean semver dirs are present).
#
# Example: to test FP16 for BGE, REPLACE the model.onnx inside
# ~/.local/share/GraXpert/bge-ai-models/2.0.0/ with the FP16
# variant. GraXpert will probe and cast automatically.

# Baseline FP32 (move FP16 out first, then time):
time ~/GraXpert/graxpert/bin/python -m graxpert.main \
    test_master.fits -cli -cmd background-extraction \
    -output baseline_fp32 -correction Subtraction -smoothing 1.0

# Swap in FP16 model.onnx, then:
time ~/GraXpert/graxpert/bin/python -m graxpert.main \
    test_master.fits -cli -cmd background-extraction \
    -output test_fp16 -correction Subtraction -smoothing 1.0

# Compare bytes:
ls -la baseline_fp32.fits test_fp16.fits
# Expect: similar size, similar visual result, FP16 case ~1.3 to 2x
# faster on Cortex-A76 (Pi 5).
```

For **denoise + decon** the speedup matters more because those
pipelines tile a full master into hundreds of windows; FP16 cuts
each tile's inference time and the total scales.

**INT8 is NOT expected to work** even with this branch. INT8 ONNX
models carry quantization parameters (scale, zero-point) that
require explicit dequant in pre/post processing. Nothing in
GraXpert does that. The cast in this branch would feed FP32 to an
INT8 model and crash, or feed INT8 if you also cast (different
code path not implemented here) and get garbage output.

## Rebasing on upstream

To rebase against upstream `main`:

```bash
git fetch upstream main
git checkout polaris/fp16-int8-quantized-models
git rebase upstream/main
# resolve conflicts in the four touched files
```

The patches are small (under 100 lines total across 4 files), so
conflicts are easy to resolve manually.

## Files changed

- `graxpert/ai_model_handling.py`
- `graxpert/background_extraction.py`
- `graxpert/denoising.py`
- `graxpert/deconvolution.py`
- `POLARIS_FP16_PATCH.md` (this file)
