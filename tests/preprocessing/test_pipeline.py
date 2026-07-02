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
