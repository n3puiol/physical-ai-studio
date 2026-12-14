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
float32 on CPUs (`inference_precision=` overrides), with a compiled-model cache outside the package
(`cache_dir=`, `$PHYSICALAI_FLUX3_CACHE`). Native packages keep the CUDA-only rule; the adapter's `auto` device
now resolves per package format.

**Export memory.** The export never builds the DiT in float32 or in full (`ov_worker/flux3_ov_weights.py`):
upstream's prepared DiT is built on the meta device, each graph loads only its own weights from
`model.safetensors` at the checkpoint's precision and upcasts them inside the graph, and it is converted,
compressed, saved and freed before the next stage; the self-check compiles each saved IR only after its
PyTorch weights are freed, and the reference prediction and whole-chunk check run in two passes (text and
observation graphs, then the step graph with their outputs replayed). `openvino.json` records peak RSS per
stage. Full-size export (6.9B DiT, 649M-parameter VAE encoder), `int8_asym`: 28.2 GB peak RSS (was 46.4 GB
plus swap), 7-9 minutes on 16 cores; `fp16` DiT: 42.6 GB, because its self-check compiles the float16 step
graph for float32 on the CPU (4 bytes per weight).

**Float16 overflow guard.** With the released weights the residual stream carries a few massive activations:
the text tokens leave `dit_text` above 4e5, past float16's 65504. On the GPU they overflowed to inf and the
SO-101 actions drifted by up to 16 degrees per chunk. The export therefore marks the residual-stream ops of the
three DiT graphs to stay float32 under a float16 precision (`ov_worker/flux3_ov_precision.py`; 53 ops of the
step graph, 40 of them LayerNorms); matmuls, attention and the MLP stay float16. `activations_scale_factor=` is
still passed through, but OpenVINO 2026.5's GPU plugin fails to compile these graphs with it, and a float32 GPU
precision runs out of device memory.

**Real-weight results** (`black-forest-labs/flux-3-action-base` trunk, which has no SO-101 heads: built with
`tests/openvino_smoke/make_trunk_policy.py` as fine-tuning starts, with a seeded random action output
projection so actions depend on the trunk; SO-101 history profile, synthetic two-camera observations, seed 7,
Euler 4 steps with CFG 3; Intel iGPU 0xb086 under WSL2, 16-core CPU). Actions are absolute joint targets in
degrees (up to 105); the reference is upstream PyTorch float32 on the CPU with real NATTEN.

| `int8_asym` DiT, fp16 VAE | first chunk max / mean abs diff | 3 chunks max / mean | step graph | steady chunk |
| --- | --- | --- | --- | --- |
| CPU (float32) | 0.81 / 0.25 | 1.70 / 0.58 | 9.8 s | 80 s |
| GPU (float16 + guard) | 1.50 / 0.32 | 2.64 / 0.84 | 0.63 s | 4.8-5.6 s |
| GPU (float16, no guard) | 15.73 / 4.24 | 26.30 / 9.38 | 0.50 s | 4.3 s |
| PyTorch float32 CPU (reference) | - | - | - | 200 s |

Per GPU chunk: 8 step calls (4 steps, two-pass CFG), 2 VAE frames (~120 ms each), `dit_observation` ~27 ms;
`dit_text` (~34 ms) and the Qwen3-VL text encoder (PyTorch bfloat16 on the CPU, 3-8 s per caption, two
captions with CFG) run once per instruction, so the first chunk takes 15-20 s. Package load 15-55 s. The worker
holds ~8 GB resident on the host (mostly Qwen3-VL); with WSL2 the GPU's allocations are not visible there.
Later chunks differ more than the first because the history and `joint_delta` integration feed each chunk's
actions back. The export's own float32 check of one chunk (model units) gives action cosine 0.99988 for
`int8_asym` and max abs diff 9e-4 for `fp16`.

Known gaps: the `fp16` DiT package (14 GB) does not fit this iGPU (OpenCL USM allocation fails at compile);
`int4_sym` is unmeasured on real weights; no SO-101 fine-tuned checkpoint or real frames were available, so
the actions above come from an untrained head on the real trunk. One text length per package (history-profile
checkpoints always use their fixed length; default-profile captions must stay within the exported 80-token
bucket); the text encoder runs in PyTorch on the CPU. Real-weight steps, one process each:
`make_trunk_policy.py`, then `real_weights.py observations|export|runtime|compare` and `reference.py
--dit-float32` (`graph_stats.py` compares per-graph outputs across devices). To run the opt-in end-to-end smoke
test (tiny random checkpoint, export, Runtime on each device, parity with native PyTorch float32):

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
