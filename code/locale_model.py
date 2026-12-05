"""Locale-conditioned extension of the original character-level Transformer."""
import json
from pathlib import Path
import sys

import torch
from torch import nn


LOCALES = ("en", "de", "fr", "es", "ru", "ar", "hi", "zh-Hans", "ja", "ko")
LOCALE_IDS = {lang: i for i, lang in enumerate(LOCALES)}


class LocaleTransformer(nn.Module):
    """Add a zero-initialized row per keyboard locale at the embedding input."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        # Supplying the weights avoids drawing anything from the backbone's RNG.
        self.locale = nn.Embedding.from_pretrained(
            base.tok.weight.new_zeros(len(LOCALES), base.tok.embedding_dim), freeze=False)

    def forward(self, tokens, locale_id=None):
        if locale_id is None:
            return self.base(tokens)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.base.tok(tokens) + self.base.pos(positions)
        if isinstance(locale_id, int):
            x = x + self.locale.weight[locale_id]
        else:
            x = x + self.locale(locale_id.long())
        for block in self.base.blocks:
            x = block(x)
        return self.base.head(self.base.ln(x))


def make_locale_model(root, vocab_size):
    sys.path.insert(0, str(Path(root).resolve()))
    from train_char_model import CharTransformer
    return LocaleTransformer(CharTransformer(vocab_size, 256, 4, 4, 512, 0.1))


def load_locale_model(root, checkpoint, device="cpu"):
    """Load a raw tagged state_dict; locale integer or [batch,1] tensor may be passed."""
    vocab = json.loads((Path(root) / "data/vocab.json").read_text(encoding="utf8"))
    model = make_locale_model(root, len(vocab))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()
