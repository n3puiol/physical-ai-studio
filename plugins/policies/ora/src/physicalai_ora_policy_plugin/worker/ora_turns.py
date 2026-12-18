# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Ora's turn rules, shared by every backend.

Ora answers each observation with either text or an action chunk. `TurnLoop` decides what to
send next; a backend runs one turn at a time. `TokenPicker` holds the token selection rules for
backends that do not bring their own (upstream's TensorRT-LLM backend does).

Needs only NumPy, plus Pillow for the JPEG round trip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from backend_base import TokenBackend

_TEMPERATURE_STEP = 0.1
_MAX_TEMPERATURE = 1.0


@dataclass(frozen=True)
class TurnResult:
    """What Ora did in one turn.

    Attributes:
        actions: Relative action chunk ``(5, 20)``, or ``None`` for a text turn.
        text: Text written in a text turn.
        task_done: Whether Ora declared the task finished.
    """

    actions: np.ndarray | None = None
    text: str = ""
    task_done: bool = False


@dataclass
class TurnLoop:
    """Run turns until Ora acts, following upstream's client.

    - The first turn of an episode, and any turn with a new instruction, must be text.
    - After a text turn, the same observation is sent again so Ora can act on it, up to a limit.
    - Once Ora declares the task done, it is not asked again until the instruction changes.
      Upstream cannot continue a finished episode, so the new instruction starts a fresh one.

    Attributes:
        backend: The loaded model.
        max_text_turns: Text turns after which one observation is given up.
        jpeg_quality: Quality of the JPEG round trip applied to every frame, or ``None``.
    """

    backend: TokenBackend
    max_text_turns: int
    jpeg_quality: int | None
    _task: str | None = field(default=None, init=False)
    _done: bool = field(default=False, init=False)

    def predict(self, frames: Mapping[str, np.ndarray], state: np.ndarray, task: str) -> dict[str, Any]:
        """Answer one observation.

        Returns:
            ``actions`` (``None`` if Ora did not act), ``text`` turns in order, and ``task_done``.
        """
        texts: list[str] = []
        instruction = task if task != self._task else None
        if instruction is None and self._done:
            return {"actions": None, "text": texts, "task_done": True}
        if self._done:
            self.reset()
        if self.jpeg_quality is not None:
            frames = {name: jpeg_round_trip(frame, self.jpeg_quality) for name, frame in frames.items()}
        for _ in range(self.max_text_turns):
            result = self.backend.turn(frames, state, instruction=instruction, force_text=instruction is not None)
            self._task, instruction = task, None
            self._done = result.task_done
            if result.text:
                texts.append(result.text)
            if result.task_done or result.actions is not None:
                return {"actions": result.actions, "text": texts, "task_done": result.task_done}
        return {"actions": None, "text": texts, "task_done": False}

    def reset(self) -> None:
        """Start a new episode."""
        self._task = None
        self._done = False
        self.backend.reset()


class TokenPicker:
    """Select tokens the way upstream's servers do.

    The first action token is always the likeliest. The rest are sampled, with two rules
    against stalling, because Ora tends to copy its own last chunk:

    - Repeat guard: while a chunk matches the previous one, one token is replaced by the next
      best choice. The guarded position starts at the last token, moves one earlier each time it
      fires, and moves back when it does not.
    - Adaptive temperature: a repeat raises the next chunk's temperature by 0.1, up to 1; any
      other chunk lowers it by 0.1, down to the starting value.
    """

    def __init__(self, decode: Mapping[str, Any], chunk_tokens: int, seed: int | None = None) -> None:
        """Create a picker from a package's decode settings."""
        self._decode = decode
        self._last = chunk_tokens - 1
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        """Start a new episode, with the same random sequence if a seed was given."""
        self._rng = np.random.default_rng(self._seed)
        self._previous: list[int] | None = None
        self._guarded = self._last
        self._fired = False
        self.temperature = float(self._decode["action_temperature"])

    def text(self, scores: np.ndarray) -> int:
        """Pick a text token.

        Returns:
            Index into *scores*.
        """
        return self._sample(scores, float(self._decode["text_temperature"]), int(self._decode["text_top_k"]))

    def action(self, scores: np.ndarray, chosen: Sequence[int]) -> int:
        """Pick the next action token, given the codes already *chosen* for this chunk.

        Returns:
            Action code: an index into *scores*, which covers action tokens only.
        """
        slot = len(chosen)
        temperature, top_k = (self.temperature, int(self._decode["action_top_k"])) if slot else (0.0, 1)
        code = self._sample(scores, temperature, top_k)
        if (
            self._decode["prevent_repeats"]
            and self._previous is not None
            and slot == self._guarded
            and [*chosen, code] == self._previous[: slot + 1]
        ):
            self._fired = True
            scores = np.array(scores, copy=True)
            scores[code] = -np.inf
            code = self._sample(scores, temperature, top_k)
        return code

    def finish_chunk(self, codes: Sequence[int]) -> None:
        """Update the rules after a complete action chunk."""
        if self._decode["prevent_repeats"]:
            base = float(self._decode["action_temperature"])
            if self._fired:
                self._guarded = max(self._guarded - 1, 0)
                self.temperature = min(self.temperature + _TEMPERATURE_STEP, _MAX_TEMPERATURE)
            else:
                self._guarded = min(self._guarded + 1, self._last)
                self.temperature = max(self.temperature - _TEMPERATURE_STEP, base)
        self._previous = list(codes)
        self._fired = False

    def _sample(self, scores: np.ndarray, temperature: float, top_k: int) -> int:
        scores = np.asarray(scores, dtype=np.float64)
        if temperature == 0 or top_k == 1:
            return int(scores.argmax())
        candidates = np.argpartition(scores, -top_k)[-top_k:] if top_k < scores.size else np.arange(scores.size)
        logits = (scores[candidates] - scores[candidates].max()) / temperature
        weights = np.exp(logits)
        return int(self._rng.choice(candidates, p=weights / weights.sum()))


def jpeg_round_trip(frame: np.ndarray, quality: int) -> np.ndarray:
    """Encode and decode an RGB frame, as upstream does to every image before the model.

    Returns:
        The decoded uint8 RGB frame.
    """
    from PIL import Image

    buffer = BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"))


__all__ = ["TokenPicker", "TurnLoop", "TurnResult", "jpeg_round_trip"]
