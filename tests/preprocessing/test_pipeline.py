from unittest.mock import patch
import pytest
from src.preprocessing.pipeline import run_preprocessing_pipeline

@patch("src.preprocessing.pipeline.extract_text_from_pdf")
@patch("src.preprocessing.pipeline.clean_text")
@patch("src.preprocessing.pipeline.chunk_text")
def test_run_preprocessing_pipeline_pdf(mock_chunk, mock_clean, mock_extract):
    mock_extract.return_value = "raw text"
    mock_clean.return_value = "cleaned text"
    mock_chunk.return_value = ["chunk 1", "chunk 2"]
    
    result = run_preprocessing_pipeline("test.pdf")
    
    mock_extract.assert_called_once_with("test.pdf")
    mock_clean.assert_called_once_with("raw text")
    mock_chunk.assert_called_once_with("cleaned text")
    assert result == ["chunk 1", "chunk 2"]

@patch("src.preprocessing.pipeline.extract_text_from_pptx")
@patch("src.preprocessing.pipeline.clean_text")
@patch("src.preprocessing.pipeline.chunk_text")
def test_run_preprocessing_pipeline_pptx(mock_chunk, mock_clean, mock_extract):
    mock_extract.return_value = "raw text pptx"
    mock_clean.return_value = "cleaned text pptx"
    mock_chunk.return_value = ["chunk pptx"]
    
    result = run_preprocessing_pipeline("test.pptx")
    
    mock_extract.assert_called_once_with("test.pptx")
    mock_clean.assert_called_once_with("raw text pptx")
    mock_chunk.assert_called_once_with("cleaned text pptx")
    assert result == ["chunk pptx"]

def test_run_preprocessing_pipeline_invalid():
    with pytest.raises(ValueError, match="Unsupported file extension"):
        run_preprocessing_pipeline("test.txt")

def test_clean_and_chunk_integration():
    from src.preprocessing.cleaner import clean_text
    from src.preprocessing.chunker import chunk_text

    raw_text = """
    Trường Đại học Kỹ thuật – Công nghệ Cần Thơ
    Khoa Công nghệ Thông tin
    Trí tuệ nhân tạo
    
    * Đây là câu thứ nhất có độ dài đủ lớn để kiểm tra việc làm sạch và chia đoạn.
    • Câu thứ hai tiếp nối câu thứ nhất để tăng số lượng từ trong đoạn văn này.
    - Câu thứ ba được thêm vào nhằm kiểm tra việc loại bỏ các dấu đầu dòng.
    + Câu thứ tư cũng có các ký tự dấu đầu dòng cần phải được làm sạch hoàn toàn.
    
    Trang 10
    1 / 5
    """
    cleaned = clean_text(raw_text)
    
    # Assert that cleaner did its job
    assert "Trường Đại học" not in cleaned
    assert "Trang 10" not in cleaned
    assert "1 / 5" not in cleaned
    assert "*" not in cleaned
    assert "•" not in cleaned
    assert "-" not in cleaned
    assert "+" not in cleaned
    
    # Now run chunker on the cleaned text
    # We use small min/max to force chunking on our short text
    chunks = chunk_text(cleaned, min_words=10, max_words=50, overlap=5)
    
    assert len(chunks) >= 1
    for chunk in chunks:
        assert len(chunk.split()) <= 50
        # Verify the content has no bullet points
        assert not chunk.startswith(("*", "•", "-", "+"))
