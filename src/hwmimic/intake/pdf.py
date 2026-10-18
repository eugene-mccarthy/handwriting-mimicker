"""Extract page images from scanned letters: a PDF, or a photo or scan saved as an image."""
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps, ImageSequence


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


def page_images(path: Path) -> list[np.ndarray]:
    """Pages of a scanned letter, as uint8 gray: every page of a PDF, or every frame of an image
    (one for a JPG or PNG; a multi-page TIFF gives several). Phone photos are turned upright first."""
    with open(path, "rb") as f:
        if f.read(5) == b"%PDF-":
            return pdf_page_images(path)
    with Image.open(path) as im:
        return [np.asarray(ImageOps.exif_transpose(frame).convert("L")) for frame in ImageSequence.Iterator(im)]
