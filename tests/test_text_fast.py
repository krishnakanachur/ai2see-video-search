"""The speed-up claims 'same vectors, less work'. This checks it on the real CLIP text tower (random weights are
enough: the claim is about the architecture, not the weights; the real weights are checked by verify_text_fast.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
open_clip = pytest.importorskip("open_clip")
from main import embed_text, embed_text_fast  # noqa: E402

TEXTS = ["Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor.",
         "a photo of the gym", "the cyclist appears", "Show a bus.",
         "Show the dark-clothed person walking left across the open gym floor toward the drinks table"]


def test_trimmed_text_encoder_matches_the_library_encoder():
    torch.manual_seed(0)
    model = open_clip.create_model("ViT-B-16-quickgelu", pretrained=None)
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-16-quickgelu")
    a = embed_text(model, tok, "cpu", TEXTS)
    b = embed_text_fast(model, tok, "cpu", TEXTS)
    assert a.shape == b.shape
    assert np.abs(a - b).max() < 1e-5
    # a short text gives the same vector alone or in a batch with a long one (the cut-off depends on the batch)
    solo = embed_text_fast(model, tok, "cpu", ["Show a bus."])
    assert np.abs(solo[0] - b[3]).max() < 1e-5
