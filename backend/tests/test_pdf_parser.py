from app.services.pdf_parser import extract_text, clean_text


def test_clean_text_strips_bullets_and_whitespace():
    raw = "Skills\u2022Python\u2022FastAPI\n\n\n\nExperience"
    cleaned = clean_text(raw)
    assert "\u2022" not in cleaned
    assert "\n\n\n" not in cleaned


def test_extract_text_returns_non_empty_string():
    # Replace this path with a real sample resume PDF in tests/fixtures/
    with open("tests/fixtures/sample_resume.pdf", "rb") as f:
        file_bytes = f.read()
    result = extract_text(file_bytes)
    assert isinstance(result, str)
    assert len(result) > 0
