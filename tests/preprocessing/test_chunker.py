from src.preprocessing.chunker import chunk_text

def test_chunk_text():
    # Generate a text of 30 sentences, each with 10 words (~300 words total)
    sentence = "Đây là một câu mẫu để kiểm tra tính năng phân đoạn."
    text = " ".join([sentence] * 30)
    chunks = chunk_text(text, min_words=100, max_words=200, overlap=30)
    
    assert len(chunks) > 1
    for chunk in chunks:
        words = chunk.split()
        assert len(words) <= 200
