import numpy as np
import pypdfium2 as pdfium

from hwmimic.form.layout import ROW_COUNT, band_rect, default_prompts
from hwmimic.form.pdf import make_form_pdf


def test_prompts_cover_alphabet_digits():
    text = " ".join(default_prompts())
    assert len(default_prompts()) == ROW_COUNT
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        assert ch in text, ch
    assert default_prompts("Leigh-on-Sea, Chalkwell")[10] == "Leigh-on-Sea, Chalkwell"


def test_bands_do_not_overlap_and_fit_page():
    rects = [band_rect(r) for r in range(ROW_COUNT)]
    for (_, _, _, y1), (_, y0, _, _) in zip(rects, rects[1:]):
        assert y1 < y0
    assert rects[-1][3] < 260


def test_form_pdf_renders_markers_and_guides(tmp_path):
    out = tmp_path / "form.pdf"
    make_form_pdf(out, "Jane Doe", default_prompts())
    img = np.asarray(pdfium.PdfDocument(str(out))[0].render(scale=100 / 72).to_pil().convert("RGB")).astype(int)
    px = 100 / 25.4
    x0, y0, x1, y1 = band_rect(0)
    band = img[int(y0 * px) + 2:int(y1 * px) - 2, int(x0 * px) + 5:int(x1 * px) - 5]
    assert (band[..., 2] - band[..., 0] > 20).any()  # light-blue guide present
    assert img[int(10 * px):int(18 * px), int(10 * px):int(18 * px)].min() < 60  # dark marker in top-left


def test_consent_text_not_split_mid_word(tmp_path):
    import re

    from pypdf import PdfReader

    from hwmimic.form.pdf import CONSENT
    pdf = tmp_path / "f.pdf"
    make_form_pdf(pdf, "Jane", default_prompts())
    text = PdfReader(str(pdf)).pages[0].extract_text()
    words = set(re.findall(r"[A-Za-z']+", text))
    for w in re.findall(r"[A-Za-z']+", CONSENT):
        assert w in words, w
