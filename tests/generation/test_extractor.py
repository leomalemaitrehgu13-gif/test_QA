from src.generation.extractor import extract_keywords

def test_extract_keywords():
    text = "Trí tuệ nhân tạo đang thay đổi thế giới. Học máy là một nhánh của trí tuệ nhân tạo."
    keywords = extract_keywords(text)
    assert len(keywords) > 0
    # Underthesea POS tagging should capture noun phrases like "Trí tuệ nhân tạo"
    assert any("trí tuệ nhân tạo" in kw.lower() for kw in keywords)

def test_extract_keywords_empty():
    assert extract_keywords("") == []
    assert extract_keywords("   ") == []

def test_extract_keywords_no_nouns():
    # Only verbs/prepositions/particles, no nouns
    assert extract_keywords("chạy đi nhanh lên") == []
