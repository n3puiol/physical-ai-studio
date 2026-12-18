# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run Ora's turns token by token, on any engine that can score the next token.

Ora uses the standard Qwen3.5 architecture with one addition. After an action turn, that turn
is *evicted*: its keys and values leave the 8 full-attention layers, while the 24 recurrent
layers keep what they saw. Text turns stay. Positions restart after the last turn that stayed,
so an evicted turn leaves no gap.

`TokenBackend` holds these rules. A subclass runs the model and owns its attention history.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import ora_patches as patches
from ora_turns import TokenPicker, TurnResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_TASK_DONE = "<|robot_task_done|>"
_THINK = "<think>"


class TokenBackend(ABC):
    """One Ora checkpoint and one episode's history."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        embodiment: str,
        cameras: list[str],
        decode: Mapping[str, Any],
        context_tokens: int,
        device: str,
        input_device: str,
        seed: int | None = None,
    ) -> None:
        """Load everything but the model.

        Subclasses load the model, then call :meth:`reset`.

        Args:
            checkpoint: Folder with the checkpoint's configuration, tokenizer and action codec.
            embodiment: Name of the robot layout, which selects normalization statistics.
            cameras: Ora camera names in the model's order.
            decode: Token selection settings.
            context_tokens: Longest attention history an episode may build up.
            device: Device that runs the model, reported to the host.
            input_device: PyTorch device for prepared inputs.
            seed: Seed for token sampling.
        """
        import torch

        self._torch = torch
        self.device = device
        self._input_device = input_device
        self._adapter, self._stats = patches.load_policy(checkpoint, embodiment)
        self._embodiment = embodiment
        self._cameras = cameras
        self._context_tokens = context_tokens
        self._max_text_tokens = int(decode["max_text_tokens"])
        self._image_token = int(self._adapter._hf_config.image_token_id)
        self._merge_size = int(self._adapter._hf_config.vision_config.spatial_merge_size)

        tokenizer = self._adapter.processor.tokenizer
        self._think = _single_token(tokenizer, _THINK)
        self._end = _single_token(tokenizer, "<|im_end|>")
        self._newline = _single_token(tokenizer, "\n")
        self._done = _single_token(tokenizer, _TASK_DONE)
        self._action_start = self._adapter._base_tokenizer_len
        self._action_end = self._action_start + self._adapter._num_action_tokens
        action = self._adapter.cfg
        self.action_start_offset = int(action.trained_action_start_offset_steps)
        self.action_steps = int(action.emitted_action_horizon)
        self.action_dim = len(self._stats.action["q01"])
        self._chunk_tokens = int(action.action_tokenizer.expected_n_tokens)
        self._picker = TokenPicker(decode, self._chunk_tokens, seed)
        self._kept_positions = 0
        self._next_position = 0

    def reset(self) -> None:
        """Forget the episode."""
        self._clear_history()
        self._kept_positions = 0
        self._picker.reset()

    @property
    @abstractmethod
    def attention_tokens(self) -> int:
        """Tokens currently held by the full-attention layers."""

    @abstractmethod
    def _clear_history(self) -> None:
        """Empty the attention history and the recurrent state."""

    @abstractmethod
    def _embed_prompt(self, input_ids: Any, pixel_values: Any, image_grid_thw: Any) -> Any:
        """Turn an observation into embeddings ``(1, tokens, width)``, images included."""

    @abstractmethod
    def _embed_tokens(self, tokens: Sequence[int]) -> Any:
        """Turn written tokens into embeddings ``(1, tokens, width)``."""

    @abstractmethod
    def _forward(self, embeddings: Any, positions: np.ndarray) -> np.ndarray:
        """Append tokens at *positions* ``(3, tokens)`` to the history.

        Returns:
            Scores over the whole vocabulary for the token that follows; the caller may change them.
        """

    @abstractmethod
    def _keep_turn(self) -> None:
        """Make everything in the attention history permanent."""

    @abstractmethod
    def _evict_turn(self) -> None:
        """Drop what was added to the attention history since the last kept turn."""

    def turn(
        self,
        frames: Mapping[str, np.ndarray],
        state: np.ndarray,
        *,
        instruction: str | None,
        force_text: bool,
    ) -> TurnResult:
        """Append one observation, let Ora answer, and keep or evict the turn.

        Returns:
            The text or the relative action chunk.
        """
        with self._torch.inference_mode():
            return self._turn(frames, state, instruction=instruction, force_text=force_text)

    def _turn(
        self,
        frames: Mapping[str, np.ndarray],
        state: np.ndarray,
        *,
        instruction: str | None,
        force_text: bool,
    ) -> TurnResult:
        inputs, positions = self._prepare(frames, state, instruction)
        longest_answer = max(self._max_text_tokens, self._chunk_tokens) + 2  # <|im_end|> and a newline close it.
        needed = self.attention_tokens + positions.shape[1] + longest_answer
        if needed > self._context_tokens:
            msg = (
                f"This episode may need {needed} tokens of attention history, more than the package's "
                f"{self._context_tokens}. Reset to start a new episode."
            )
            raise RuntimeError(msg)

        scores = self._forward(self._embed_prompt(**inputs), positions + self._kept_positions)
        self._next_position = self._kept_positions + int(positions.max()) + 1
        route = self._think if force_text else self._route(scores)
        if route == self._done:
            return TurnResult(task_done=True)
        if route < self._action_start:
            result = self._write(route)
            self._kept_positions = self._next_position
            self._keep_turn()
            return result
        actions = self._act(scores)
        self._evict_turn()
        return TurnResult(actions=actions)

    def _route(self, scores: np.ndarray) -> int:
        """Pick the first token: start thinking, declare the task done, or start an action.

        Returns:
            Token id.
        """
        allowed = np.array([self._think, self._done, *range(self._action_start, self._action_end)])
        return int(allowed[scores[allowed].argmax()])

    def _write(self, token: int) -> TurnResult:
        tokens: list[int] = []
        while token != self._end and len(tokens) < self._max_text_tokens:
            tokens.append(token)
            scores = self._append(token)
            scores[self._action_start : self._action_end] = -np.inf
            token = self._picker.text(scores)
            if token == self._done:
                return TurnResult(text=self._decode_text(tokens), task_done=True)
        self._append(self._end, self._newline)
        return TurnResult(text=self._decode_text(tokens))

    def _act(self, scores: np.ndarray) -> np.ndarray:
        codes = [self._picker.action(scores[self._action_start : self._action_end], [])]
        while len(codes) < self._chunk_tokens:
            scores = self._append(self._action_start + codes[-1])
            codes.append(self._picker.action(scores[self._action_start : self._action_end], codes))
        # Nothing is chosen after the last code, so it closes the turn in a single step.
        self._append(self._action_start + codes[-1], self._end, self._newline)
        self._picker.finish_chunk(codes)
        tokens = [self._action_start + code for code in codes]
        action = self._adapter._finalize_action(tokens, self._stats.action, return_token_text=False)
        return np.asarray(action.actions, dtype=np.float32)

    def _append(self, *tokens: int) -> np.ndarray:
        positions = np.tile(np.arange(self._next_position, self._next_position + len(tokens)), (3, 1))
        self._next_position += len(tokens)
        return self._forward(self._embed_tokens(tokens), positions)

    def _decode_text(self, tokens: list[int]) -> str:
        text = self._adapter.processor.tokenizer.decode(tokens, skip_special_tokens=False)
        return text.replace(_THINK, "").replace("</think>", "").strip()

    def _prepare(
        self,
        frames: Mapping[str, np.ndarray],
        state: np.ndarray,
        instruction: str | None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Render the observation with Ora's own adapter, as upstream's backend does.

        Returns:
            Model inputs, and positions ``(3, tokens)`` that start at 0.
        """
        from ora.data.types import BaseObservation, ImageContent, Message, RobotStateContent, TextContent
        from ora.models.qwen3_5.mrope import compute_mrope_positions
        from PIL import Image

        content: list[Any] = []
        for camera in self._cameras:
            content.extend((
                TextContent(type="text", text=f"{camera}: "),
                ImageContent(type="image", image=Image.fromarray(frames[camera]), key=camera),
            ))
        content.append(
            RobotStateContent(
                type="robot_state",
                state=self._torch.tensor(np.asarray(state, dtype=np.float32)),
                stats=self._stats.state,
            ),
        )
        if instruction:
            content.append(TextContent(type="text", text=instruction))
        observation = BaseObservation(
            kind="vla",
            messages=[Message(role="user", content=content)],
            embodiment_id=self._embodiment,
        )
        observation.metadata["enable_thinking"] = True
        # Upstream reads nothing from the model but the device of its first parameter.
        placement = SimpleNamespace(parameters=lambda: iter([self._torch.empty(0, device=self._input_device)]))
        inputs, _ = self._adapter._prepare_decode_inputs(
            observation,
            placement,
            enable_thinking=True,
            is_action_generation=True,
        )
        positions = compute_mrope_positions(
            inputs["input_ids"][0].cpu(),
            inputs["mm_token_type_ids"][0].cpu(),
            inputs["image_grid_thw"].cpu(),
            spatial_merge_size=self._merge_size,
        ).numpy()
        wanted = ("input_ids", "pixel_values", "image_grid_thw")
        return {key: inputs[key] for key in wanted}, positions - positions.min()


def _single_token(tokenizer: Any, text: str) -> int:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) != 1:
        msg = f"Expected {text!r} to be one token, got {tokens}."
        raise RuntimeError(msg)
    return int(tokens[0])


__all__ = ["TokenBackend"]
