"""CLIP text encoder wrapper."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPTokenizer


class CLIPEncoder(nn.Module):
    """Encodes a natural-language instruction with CLIP's text tower.

    Args:
        model_path: Local directory holding the Hugging Face weights.
        max_length: Token budget; sequences are padded/truncated to it.
        frozen: Freeze the encoder and keep it in eval mode.
        device: Device the tokenised batch is moved to.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
    """

    def __init__(
        self,
        model_path: str,
        max_length: int = 77,
        frozen: bool = True,
        device: str = "cpu",
    ) -> None:
        super().__init__()

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"CLIP model not found in {model_path}. "
                "Run 'python scripts/download_models.py' to download it."
            )

        self.device = device
        self.frozen = frozen
        self.max_length = max_length

        self.tokenizer = CLIPTokenizer.from_pretrained(model_path)
        self.language_encoder = CLIPModel.from_pretrained(model_path).text_model

        self.language_encoder.requires_grad_(not frozen)
        self.language_encoder.train(mode=not frozen)

    def tokenization(self, text: str | list[str]) -> dict[str, torch.Tensor]:
        """Tokenise one instruction or a batch of them.

        Args:
            text: Instruction string, or list of strings.

        Returns:
            Tokeniser output moved to ``self.device``.
        """
        return self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

    def forward(self, text_tokens: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode tokenised text into per-token hidden states.

        Args:
            text_tokens: Output of :meth:`tokenization`.

        Returns:
            Tensor of shape ``(B, max_length, language_dim)``.
        """
        if self.frozen:
            with torch.no_grad():
                return self.language_encoder(**text_tokens).last_hidden_state
        return self.language_encoder(**text_tokens).last_hidden_state

    def encode_sentence(self, text: str | list[str]) -> torch.Tensor:
        """Encode text into one sentence-level embedding per instruction.

        CLIP pools a sequence at the end-of-text token, so the hidden state at
        that position is taken as the sentence embedding.

        Args:
            text: Instruction string, or list of strings.

        Returns:
            Tensor of shape ``(B, language_dim)``.
        """
        tokens = self.tokenization(text)
        # Position of the first EOT token in each sequence.
        eot_positions = (tokens["input_ids"] == self.tokenizer.eos_token_id).int().argmax(dim=-1)
        hidden_states = self(tokens)
        return hidden_states[torch.arange(hidden_states.shape[0]), eot_positions]
