"""Extract page images from scanned-letter PDFs."""
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium


def pdf_page_images(path: Path) -> list[np.ndarray]:
    pdf = pdfium.PdfDocument(str(path))
    pages = []
    for page in pdf:
        image = None
        for obj in page.get_objects():
            if obj.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE:
                image = obj.get_bitmap(render=False).to_pil().convert("L")
                break
        if image is None:
            image = page.render(scale=300 / 72).to_pil().convert("L")
        pages.append(np.asarray(image))
    return pages
