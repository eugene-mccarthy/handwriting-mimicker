import numpy as np
import pytest
import torch

from hwmimic.engine.emuru import EmuruEngine


def _ref():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (520, 80), 255)
    ImageDraw.Draw(img).text((10, 15), "hello from the style line", fill=0, font=ImageFont.load_default(size=36))
    return np.asarray(img)


@pytest.fixture(scope="module")
def engine():
    return EmuruEngine()


@pytest.mark.model
def test_kv_cache_matches_original_loop():
    # The original loop is fp32-only and memory-hungry, so compare like with like on the CPU.
    engine = EmuruEngine(device="cpu", half=False)
    m = engine.model
    style = engine.style_tensor(_ref())
    torch.manual_seed(0)
    _, canvas, _ = m._generate(texts=["hello from the style line Dear Helen"], imgs=style.unsqueeze(0),
                               max_new_tokens=12, stopping_criteria="none")
    torch.manual_seed(0)
    zseq, new, _ = engine.generate_latents(style, "hello from the style line", ["Dear Helen"],
                                           max_new_tokens=12, stop=False)
    L = zseq.shape[1]
    assert torch.allclose(canvas[:, L:L + 12], new, atol=1e-3)


@pytest.mark.model
def test_generate_batch_returns_images_and_is_deterministic(engine):
    texts = ["Dear Helen,", "27 Marine Parade"]
    a = engine.generate(_ref(), "hello from the style line", texts, seed=7)
    b = engine.generate(_ref(), "hello from the style line", texts, seed=7)
    assert len(a) == 2 and all(i.shape[0] == 64 and i.dtype == np.uint8 for i in a)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[1].shape[1] > a[0].shape[1] * 0.8
