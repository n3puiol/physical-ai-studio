# Ora policy plugin

Runs [Ora](https://github.com/amazon-far/Ora), a 9B vision-language-action model for two-arm robots, in Physical AI Runtime. Ora's dependencies conflict with Runtime's, so the model runs in a separate worker process with its own pinned environment.

**Status: early.** Ora runs on Intel GPUs through OpenVINO, at about 1.4 s per action turn on a Panther Lake laptop. That suits simulation that waits for the model, not real-time control, which needs 167 ms.

| Format      | Runs on                          | Status                                                   |
| ----------- | -------------------------------- | -------------------------------------------------------- |
| `openvino`  | Intel GPU, or CPU (very slow)    | Default. Works, with INT8 weights.                       |
| `reference` | CPU or NVIDIA GPU, plain PyTorch | Works, but slow. Use it on NVIDIA GPUs or to check runs. |

## Install

From `library/`, install the plugin with the PyTorch build for your machine (`cpu`, `cu132` or `xpu`):

```bash
uv sync --extra cpu --extra ora
```

This can export and run packages. To only run them, install `plugins/policies/ora` without its `export` extra, which leaves out `physicalai-train`. Training is not supported.

The first export or load installs a second environment, pinned to one Ora commit, for the worker:

| Environment | Contents                                                                      | Size               |
| ----------- | ----------------------------------------------------------------------------- | ------------------ |
| `openvino`  | Our own locked OpenVINO project, added to the checkout. Linux on x86-64 only. | 1.5 GB             |
| `reference` | Ora's own project and lock file, unchanged                                    | several times more |

`pai engine prepare ora` installs `reference` ahead of time, and `pai engine prepare ora --enablement openvino` the other.

## Export

Download a checkpoint, then package it:

```bash
hf download Amazon-FAR/Ora-BF16 --revision 88b958391af7f29bcbbd166727d104d45391b713 --local-dir Ora-BF16
```

```python
from physicalai_ora_policy_plugin.engine import OraEngine

OraEngine.export(
    "Ora-BF16",
    "ora-package",
    backend="openvino",
    cameras={"base_0_rgb": "overview", "left_wrist_0_rgb": "left", "right_wrist_0_rgb": "right"},
    camera_shapes={"base_0_rgb": (480, 640), "left_wrist_0_rgb": (480, 640), "right_wrist_0_rgb": (480, 640)},
)
```

- `camera_shapes` defaults to upstream's simulation, 450x600 for every camera.
- The package plays five actions per prediction, for a robot or simulator that waits for the model. For one that does not wait, export with `lockstep=False` and use the settings in [configs/runtime_async.yaml](configs/runtime_async.yaml); other settings repeat some actions and skip others.
- `decode` changes how Ora picks tokens, for example `decode={"action_temperature": 0.0}`.
- `backend="openvino"` (the default) also converts the model. This takes about two minutes and needs up to 24 GB of memory and 30 GB of free disk space; the package takes 11 GB. `reference` only copies the checkpoint.
- The exporter copies only known file names. It checks Ora's configuration, normalization statistics and action codec against the digests in the checkpoint. The checkpoint has no digest for the weights or tokenizer, so the package only records theirs.

## Run

```python
from physicalai.inference import InferenceModel

with InferenceModel("ora-package") as model:  # stops the worker at the end
    model.reset()  # at the start of every episode
    actions = model.predict_action_chunk(observation)
```

For `openvino`, `device="auto"` picks a discrete Intel GPU, then an integrated one, then the CPU. Name a device with `device="gpu.1"` or `device="cpu"`. The opening plan of an episode takes about 25 s on the laptop, because Ora writes over 200 tokens before its first action.

## Inputs and outputs

State and action are 20 values: left arm, then right arm. Each arm has:

| Columns | Meaning                                                     |
| ------- | ----------------------------------------------------------- |
| 0-2     | Hand position in meters, in one frame shared by both arms   |
| 3-8     | Hand rotation: the first two columns of its rotation matrix |
| 9       | Gripper, 0 = open and 1 = closed                            |

Actions are absolute targets. Robots that take joint angles need inverse kinematics, which this plugin does not provide.

Ora remembers the whole episode, so call `reset()` between episodes. If a prediction fails, the adapter refuses further ones until `reset()`. Ora picks some tokens at random; to replay an episode exactly, pass `seed=` to `InferenceModel`. It also writes text, such as its plan, which appears in the log at `INFO`. When it declares the task finished, the robot holds its last target and the adapter's `task_done` becomes true.

## Tests

```bash
library/.venv/bin/python -m pytest plugins/policies/ora/tests
```
