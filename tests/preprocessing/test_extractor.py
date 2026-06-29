from unittest.mock import MagicMock, patch
import pytest
from src.preprocessing.extractor import extract_text_from_pdf, extract_text_from_pptx

@patch("src.preprocessing.extractor.PdfReader")
def test_extract_text_from_pdf(mock_pdf_reader):
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Page 1 content"
    mock_reader_instance = MagicMock()
    mock_reader_instance.pages = [mock_page]
    mock_pdf_reader.return_value = mock_reader_instance

    result = extract_text_from_pdf("dummy.pdf")
    assert result == "Page 1 content"

@patch("src.preprocessing.extractor.Presentation")
def test_extract_text_from_pptx(mock_presentation):
    mock_shape = MagicMock()
    mock_shape.text = "Slide 1 text"
    mock_slide = MagicMock()
    mock_slide.shapes = [mock_shape]
    mock_prs_instance = MagicMock()
    mock_prs_instance.slides = [mock_slide]
    mock_presentation.return_value = mock_prs_instance

    result = extract_text_from_pptx("dummy.pptx")
    assert result == "Slide 1 text"
