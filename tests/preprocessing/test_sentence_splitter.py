from src.preprocessing.sentence_splitter import split_sentences

def test_split_sentences():
    text = "GS. Nguyễn Văn A dạy môn AI. Môn này rất hay! Bạn có thích học không?"
    expected = [
        "GS. Nguyễn Văn A dạy môn AI.",
        "Môn này rất hay!",
        "Bạn có thích học không?"
    ]
    assert split_sentences(text) == expected
