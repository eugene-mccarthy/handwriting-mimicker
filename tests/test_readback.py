# tests/test_readback.py
import numpy as np
import pytest

from hwmimic.engine.readback import cer, matches, needs_strict, same_words


def test_cer():
    assert cer("hello", "hello") == 0
    assert cer("hello", "helo") == pytest.approx(0.2)
    assert cer("", "") == 0


def test_strict_rules():
    assert matches("SS9 2NA", "ss92na", strict=True)
    assert not matches("SS9 2NA", "SS 2NA", strict=True)
    assert not matches("27 Marine Parade", "2 Marine Parade", strict=True)


def test_strict_confusable_characters():
    assert matches("SS0 7JE", "SSO 7JE", strict=True)
    assert matches("SS9 1AP", "559 lAP", strict=True)
    assert matches("52a Leigh Hill", "5Za Leigh HiII", strict=True)
    assert matches("SS1 2EF", "SSl Z EF", strict=True)
    assert matches("4 Chalkwell Avenue", "4 Chalkwell Avenue", strict=True)
    assert not matches("SS9 2NA", "SS 2NA", strict=True)
    assert not matches("SS9 2NA", "SS9 2NAA", strict=True)
    assert not matches("SS9 2NA", "SS9 3NA", strict=True)


def test_punctuation_and_spacing():
    assert matches("letter.", "letter .", False)
    assert matches("SS9 2NA", "SS9 2NA.", True)
    assert matches("SS9 2NA", ". 559 2NA.", True)
    assert not matches("SS9 2NA", "SSG 2NA", True)
    assert not matches("SS9 2NA", "SS 2NA", True)


def test_default_tolerance_is_calibrated():
    import inspect

    from hwmimic.engine.generator import Generator
    d = inspect.signature(matches).parameters["tolerance"].default
    assert inspect.signature(Generator).parameters["tolerance"].default == d


def test_lenient_rules():
    assert matches("Thank you for reading my letter.", "Thank you for reading my letter", strict=False)
    assert not matches("Thank you for reading my letter.", "Thank you for (eading my lettter.", strict=False, tolerance=0.05)
    assert not matches("Thank you for reading my letter.", "Thank yo (eadinq my lettxr.", strict=False)
    assert matches("Thank you for reading my letter.", "Thank you , for reading my letter .", strict=False)


def test_lenient_changed_word_fails_within_tolerance():
    # Broken letters the recogniser reads as a neighbouring real word: one character off, a wrong word on paper.
    assert not matches("of the roads after a long winter.", "on the roads after a long winter .", strict=False)
    assert not matches("If you have questions", "I you have questions", strict=False)
    assert not matches("I want to see empty", '" want to see empty', strict=False)
    assert not matches("winter, and I knocked on", "winter, and I h.nocked on", strict=False)
    assert not matches("safer crossing is a", "safer crossing is is a", strict=False)
    assert not matches("Thank you for reading my letter.", "Thank you for (eading my lettter.", strict=False)


def test_lenient_word_check_ignores_punctuation_case_and_spacing():
    assert matches("shops filled, buses that", "shops filled . buses that", strict=False)
    assert matches("the state of the", "the State of the", strict=False)
    assert same_words("Leigh-on-Sea", "Leigh - on - Sea")
    assert same_words("we don't stop", "we don ' t stop")
    assert not same_words("we don't stop", "we don t stop now")


def test_lenient_known_recogniser_misreads_pass():
    # TrOCR reads a clearly written "Ms" as "Mr" in most takes; flagging it would flag every such letter.
    assert matches("Dear Ms Nakamura,", "Dear Mr Nakamura ,", strict=False)
    assert not matches("Dear Mr Nakamura,", "Dear Ms Nakamura ,", strict=False)


def test_needs_strict():
    assert needs_strict("27 Marine Parade") and not needs_strict("Dear Helen,")


@pytest.mark.model
def test_trocr_reads_clean_print():
    from PIL import Image, ImageDraw, ImageFont

    from hwmimic.engine.readback import TrOCRReader
    img = Image.new("L", (600, 80), 255)
    ImageDraw.Draw(img).text((10, 15), "Dear Helen", fill=0, font=ImageFont.load_default(size=40))
    (text,) = TrOCRReader(batch_size=2).read([np.asarray(img)])
    assert matches("Dear Helen", text, strict=False, tolerance=0.2)
