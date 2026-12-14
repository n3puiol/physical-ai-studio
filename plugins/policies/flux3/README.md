# Physical AI FLUX 3 Action Policy Plugin

Trains [FLUX 3 Action](https://github.com/black-forest-labs/flux-action) with Black Forest Labs' own trainer
in a locked worker environment managed by `physicalai.isolate`. The worker project (`envs/default/`) pins
`flux-action` to commit `aea7863f` with torch 2.10 (CUDA 12.8) and the matching NATTEN wheel. Training and native
inference require Linux and NVIDIA GPUs; [OpenVINO packages](#openvino-prototype) run on Intel GPUs and CPUs.

## Train on a LeRobot dataset

Install with the library's `flux3` extra (`uv sync --extra flux3 --extra cu132` from `library/`), then:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 uv run physicalai train flux3 \
  --dataset-path ~/data/so101_sort_10 \
  --camera scene=observation.images.overview --camera wrist=observation.images.wrist \
  --output-dir runs/flux3-so101 \
  --max-steps 2000 --global-batch-size 32 --save-steps 500 --save-total-limit 1
```

This indexes the dataset, resolves upstream's SO-101 recipe (`recipes/so101.json`, copied unchanged) into
`<output-dir>/flux3_train.json`, and trains on every visible GPU, under `torchrun` when there are several. It
splits the global batch across GPUs, scales the LR warmup schedule to `--max-steps`, sizes `visits_per_epoch`
so small datasets fill an update, and indexes windows as long as the policy's action chunk. The base model
defaults to `black-forest-labs/flux-3-action-base` (gated on the Hub); `--base-model-path` takes another repository
or a local folder. `--override KEY=VALUE` sets any training field. Run `physicalai train flux3 --help` for all options.

Full fine-tuning updates 6.9B parameters: plan on several 80 GB GPUs, and on PCIe-only machines where NCCL
peer-to-peer hangs, set `NCCL_P2P_DISABLE=1`. Note that cancelling a multi-GPU `torchrun` job via Studio's
training hook currently sends `SIGTERM` to the `torchrun` parent PID only (upstream `physicalai.isolate`
caveat), so verify worker GPU processes exit cleanly after cancellation.

A first argument that is not an option runs that `flux-action` command in the worker environment:

```bash
uv run physicalai train flux3 export-checkpoint --checkpoint runs/flux3-so101/step-2000 \
  --output runs/flux3-so101/export --dtype bfloat16
uv run physicalai train flux3 evaluate --checkpoint runs/flux3-so101/export \
  --source-root ~/data/so101_sort_10 --index-dir runs/flux3-so101/index
```

## Python API & Runtime deployment

`Flux3Engine.run()` indexes a dataset and trains the same way over the engine protocol, with progress (every
`log_every` steps) and cancellation. Its settings are `config` (a `flux-action` training JSON), `cameras`, and optional
`overrides` and `index` (`index-lerobot` options).

`Flux3Engine.export()` stages an atomic Physical AI Runtime package (`manifest.json` + `flux3_action.flux3/` with
`package.json` and the standalone `model/` checkpoint) from a training `Run`, a training run directory, a `step-N`
checkpoint, or an already-exported standalone directory. The plugin's lightweight base install registers the `flux3`
Runtime adapter (`physicalai.inference.adapters`) without `physicalai-train` or `torch` on the host:

```python
from physicalai.engine import Engine
from physicalai.inference import InferenceModel

package = Engine.get("flux3").export(
    "runs/flux3-so101",
    "exports/flux3-so101",
    cameras={"images.scene": "overview", "images.wrist": "wrist"},
)

with InferenceModel(package, device="cuda", seed=42) as model:
    action = model.select_action(obs)
    model.reset()
```

Optional `video_vae_id` and `text_encoder_id` overrides may be passed to `export()` or `InferenceModel(...)` to point
the isolated worker at cached or local shared frozen components. Pass `frame_hw=(H, W)` explicitly when exporting a
standalone directory that has no accompanying `flux3_train.json` (for example `(256, 256)` for SO-101 or `(360, 640)`
for DROID). On `Flux3RuntimeAdapter`, `offline=False` (default) allows `uv` to provision the locked worker environment
on first run while `hub_offline=True` (default) forces `HF_HUB_OFFLINE=1` inside the worker during inference.

### OpenVINO (prototype)

`export(..., backend="openvino")` converts the policy to OpenVINO graphs for Intel GPUs (and CPUs). The export
and the inference both run in a second locked worker environment (`envs/openvino/`: the same `flux-action`
commit with CPU Torch, OpenVINO 2026.5.1 and NNCF; no NATTEN, no CUDA). Upstream code is not patched: the
plugin's worker (`ov_worker/`) swaps in what OpenVINO cannot convert, inside its own process only (a
pure-PyTorch neighborhood attention for NATTEN, a rank-4 view for the VAE's q/k RMSNorm, host-side RoPE
tables and timestep sinusoids).

```python
package = Engine.get("flux3").export(
    "runs/flux3-so101",
    "exports/flux3-so101-ov",
    backend="openvino",
    cameras={"images.scene": "overview", "images.wrist": "wrist"},
    weights="int8_asym",  # DiT weights: int8_asym (default), int4_sym (group 128), fp16, fp32
)

with InferenceModel(package, device="GPU", seed=42) as model:  # "auto", "GPU", "GPU.N", "CPU", "xpu[:N]"
    action = model.select_action(obs)
```

The package holds four static-shape IRs under `flux3_action.flux3/openvino/`: `vae_encoder` (one canvas frame
to its latent), `dit_text` (per caption), `dit_observation` (per request) and `dit_step` (one denoiser call,
with the step's modulation folded in), plus the policy `config.json`. `package.json` records the weight
formats, token shapes and the export's OpenVINO-vs-PyTorch float32 check (per graph and for one whole action
chunk). Upstream `FluxActionPolicy` still runs everything around the networks in the worker: observation
history, canvas composition, the Qwen3-VL text encoder (PyTorch on the CPU, cached per caption), seeded CPU
noise, the Euler/UniPC solver with two-pass CFG, and the action queue. Graphs compile with float16 on GPUs and
float32 on CPUs (`inference_precision=` overrides; `activations_scale_factor=` sets OpenVINO's float16
overflow guard), with a compiled-model cache outside the package (`cache_dir=`, `$PHYSICALAI_FLUX3_CACHE`).
Native packages keep the CUDA-only rule; the adapter's `auto` device now resolves per package format.

Known gaps: only random-weight checkpoints have been run (tiny end to end; real widths with 1 early and 2 or 6
joint blocks through the export and on the GPU). The export builds the DiT in float32 on the CPU: 17.5 GB peak
RSS for 1 + 2 blocks, about 4 bytes more per parameter, so the 6.9B DiT needs a bfloat16 or per-graph export
before it fits a 31 GB host. One text length per package (history-profile checkpoints always
use their fixed length; default-profile captions must stay within the exported 80-token bucket); `int4_sym` and
`int8_asym` accuracy on real weights is unmeasured; the text encoder runs in PyTorch on the CPU. To run the
opt-in end-to-end smoke test (tiny random checkpoint, export, Runtime on each device, parity with native
PyTorch float32):

```bash
FLUX3_OPENVINO_SMOKE=1 FLUX3_OPENVINO_SMOKE_DEVICES=GPU,CPU \
  uv run --project plugins/policies/flux3 --extra train --extra tests \
  pytest plugins/policies/flux3/tests/test_openvino_smoke.py
```

### Security / Trust Model

Treat `.flux3` packages and local `video_vae_id` / `text_encoder_id` overrides as trusted artifacts (equivalent to
code). Upstream `flux_action.models.video_vae.load_video_vae` can read PyTorch distributed checkpoint metadata when
given local directory paths.

```bash
uv run --project plugins/policies/flux3 --extra train --extra tests pytest plugins/policies/flux3/tests
```
