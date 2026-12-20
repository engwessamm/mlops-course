from sentiment.data import clean_text


def test_alef_forms_become_one():
    assert clean_text("أحمد إبراهيم آمال") == "احمد ابراهيم امال"


def test_tashkeel_and_tatweel_removed():
    assert clean_text("مُمْتـــاز") == "ممتاز"


def test_taa_marbuta_and_alef_maqsura():
    assert clean_text("جودة على") == "جوده علي"


def test_extra_spaces_removed():
    assert clean_text("  جميل    جدا ") == "جميل جدا"