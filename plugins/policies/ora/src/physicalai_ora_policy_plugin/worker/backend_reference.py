# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run Ora with plain PyTorch and Transformers.

Correct but slow: use it to check faster backends and to evaluate where simulation can wait.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backend_base import TokenBackend

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np


class ReferenceBackend(TokenBackend):
    """Score tokens with the BF16 weights in Transformers."""

    def __init__(self, checkpoint: Path, *, device: str, **options: Any) -> None:
        """Load the checkpoint onto *device*.

        Raises:
            RuntimeError: If the weights do not exactly fit the architecture.
        """
        import torch
        from transformers import Qwen3_5ForConditionalGeneration

        device = _torch_device(device)
        super().__init__(checkpoint, device=device, input_device=device, **options)
        self._model, report = Qwen3_5ForConditionalGeneration.from_pretrained(
            checkpoint,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
            trust_remote_code=False,
        )
        problems = {key: report[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys") if report[key]}
        if problems:
            msg = f"The checkpoint does not fit {type(self._model).__name__}: {problems}."
            raise RuntimeError(msg)
        self._model.to(self.device).eval()
        self._text_config = self._model.config.text_config
        self._attention_layers = [
            index for index, kind in enumerate(self._text_config.layer_types) if kind == "full_attention"
        ]
        self.reset()

    @property
    def attention_tokens(self) -> int:
        """Tokens currently held by the full-attention layers."""
        layer = self._cache.layers[self._attention_layers[0]]
        return layer.get_seq_length() if layer.is_initialized else 0

    def _clear_history(self) -> None:
        from transformers import DynamicCache

        self._cache: Any = DynamicCache(config=self._text_config)
        self._kept_tokens = 0

    def _embed_prompt(self, input_ids: Any, pixel_values: Any, image_grid_thw: Any) -> Any:
        embeddings = self._model.get_input_embeddings()(input_ids)
        images = self._model.model.get_image_features(pixel_values, image_grid_thw).pooler_output
        if isinstance(images, (list, tuple)):
            images = self._torch.cat(list(images))
        slots = (input_ids == self._image_token)[..., None].expand_as(embeddings)
        return embeddings.masked_scatter(slots, images.to(embeddings))

    def _embed_tokens(self, tokens: Sequence[int]) -> Any:
        return self._model.get_input_embeddings()(self._torch.tensor([tokens], device=self.device))

    def _forward(self, embeddings: Any, positions: np.ndarray) -> np.ndarray:
        torch = self._torch
        kept, new = self.attention_tokens, embeddings.shape[1]
        # Evicted turns are gone from the cache, so everything left is visible.
        visible = torch.ones(new, kept + new, dtype=torch.bool, device=self.device).tril(kept)[None, None]
        hidden = self._model.model.language_model(
            inputs_embeds=embeddings,
            attention_mask={"full_attention": visible, "linear_attention": None},
            position_ids=torch.from_numpy(positions)[:, None].to(self.device),
            past_key_values=self._cache,
            use_cache=True,
        ).last_hidden_state
        return self._model.lm_head(hidden[0, -1]).float().cpu().numpy()

    def _keep_turn(self) -> None:
        self._kept_tokens = self.attention_tokens

    def _evict_turn(self) -> None:
        extra = self.attention_tokens - self._kept_tokens
        for index in self._attention_layers:
            self._cache.layers[index].crop(-extra)


def _torch_device(requested: str) -> str:
    import torch

    if requested.lower() not in {"auto", ""}:
        return requested.lower()
    if torch.cuda.is_available():
        return "cuda"
    return "xpu" if torch.xpu.is_available() else "cpu"


__all__ = ["ReferenceBackend"]
