from unittest.mock import MagicMock, patch
import pytest
from src.generation.generator import VietnameseQAGenerator

class MockInputs(dict):
    def to(self, device):
        return self

@patch("src.generation.generator.AutoTokenizer")
@patch("src.generation.generator.AutoModelForSeq2SeqLM")
def test_generator_mocked(mock_model_class, mock_tokenizer_class):
    # Setup mock tokenizer
    mock_tokenizer = MagicMock()
    mock_tokenizer.__len__.return_value = 30000
    mock_tokenizer.return_value = MockInputs(input_ids=[1, 2, 3])
    mock_tokenizer.decode.return_value = "Mô hình học máy là gì?"
    mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer

    # Setup mock model
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model.generate.return_value = [[1, 2, 3]]
    mock_model_class.from_pretrained.return_value = mock_model

    # Initialize generator
    generator = VietnameseQAGenerator(model_path="dummy-path")
    context = "Học máy là một nhánh của trí tuệ nhân tạo."
    
    # Mock the extract_keywords to return a list
    with patch("src.generation.generator.extract_keywords", return_value=["Học máy"]):
        qa_pairs = generator.generate_qa_pairs(context)
        
    assert len(qa_pairs) == 1
    assert qa_pairs[0] == ("Mô hình học máy là gì?", "Học máy")


@patch("src.generation.generator.AutoTokenizer")
@patch("src.generation.generator.AutoModelForSeq2SeqLM")
def test_rank_and_filter(mock_model_class, mock_tokenizer_class):
    # Setup mock tokenizer and model to initialize the generator
    mock_tokenizer = MagicMock()
    mock_tokenizer.__len__.return_value = 30000
    mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
    
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model_class.from_pretrained.return_value = mock_model
    
    generator = VietnameseQAGenerator(model_path="dummy-path")
    
    context = "Học máy là một nhánh của trí tuệ nhân tạo nhằm xây dựng các mô hình."
    
    # Test cases to evaluate _rank_and_filter
    # Each item: (question, answer, expected_score, passes_filter)
    # Let's verify our scoring calculation:
    # 1) "Mô hình học máy là gì?"
    #    - Length: 6 words. score += 10.
    #    - Interrogative: contains "là gì". score += 15.
    #    - Repetition: not in context. score += 0.
    #    - Total score: 25. (Passes >= 5)
    #
    # 2) "nhánh của trí tuệ nhân tạo"
    #    - Length: 6 words. score += 10.
    #    - Interrogative: none. score += 0.
    #    - Repetition: is in context ("nhánh của trí tuệ nhân tạo" matches exactly). score -= 15.
    #    - Total score: -5. (Fails < 5)
    #
    # 3) "Học máy là gì?"
    #    - Length: 4 words. score += 0.
    #    - Interrogative: contains "là gì". score += 15.
    #    - Repetition: not in context. score += 0.
    #    - Total score: 15. (Passes >= 5)
    #
    # 4) "Ai?"
    #    - Length: 1 word. score -= 10.
    #    - Interrogative: none. score += 0.
    #    - Repetition: not in context. score += 0.
    #    - Total score: -10. (Fails < 5)
    
    pairs = [
        ("Mô hình học máy là gì?", "học máy"),
        ("nhánh của trí tuệ nhân tạo", "trí tuệ nhân tạo"),
        ("Học máy là gì?", "học máy"),
        ("Ai?", "ai")
    ]
    
    ranked = generator._rank_and_filter(pairs, context)
    
    # Should keep only the passing ones: "Mô hình học máy là gì?" (score 25) and "Học máy là gì?" (score 15)
    # Sorted by score descending:
    # 1. "Mô hình học máy là gì?" (score 25)
    # 2. "Học máy là gì?" (score 15)
    assert len(ranked) == 2
    assert ranked[0] == ("Mô hình học máy là gì?", "học máy")
    assert ranked[1] == ("Học máy là gì?", "học máy")


@patch("src.generation.generator.AutoTokenizer")
@patch("src.generation.generator.AutoModelForSeq2SeqLM")
def test_rank_and_filter_deduplication(mock_model_class, mock_tokenizer_class):
    mock_tokenizer = MagicMock()
    mock_tokenizer.__len__.return_value = 30000
    mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
    
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model_class.from_pretrained.return_value = mock_model
    
    generator = VietnameseQAGenerator(model_path="dummy-path")
    context = "Học máy là một nhánh của trí tuệ nhân tạo."
    
    # Check duplicate questions (case-insensitive) - should keep the one with higher score
    # "Học máy là gì?" (5 words) -> score: 15 (length: 0, interrogative "là gì": +15, repetition: 0)
    # "học máy là gì?" (5 words) -> score: 15 (same score, duplicate should be removed)
    # "Mô hình học máy là gì?" (6 words) -> score: 25
    pairs = [
        ("Học máy là gì?", "học máy 1"),
        ("học máy là gì?", "học máy 2"),
        ("Mô hình học máy là gì?", "mô hình")
    ]
    
    ranked = generator._rank_and_filter(pairs, context)
    
    # Expected output:
    # 1. "Mô hình học máy là gì?" (score 25)
    # 2. "Học máy là gì?" (score 15) (first occurrence of the duplicate, or the one with higher score.
    #    Since we sort first, the order is:
    #    - "Mô hình học máy là gì?" (25)
    #    - "Học máy là gì?" (15)
    #    - "học máy là gì?" (15)
    #    Deduplication keeps the first seen: "Mô hình học máy là gì?" and "Học máy là gì?")
    assert len(ranked) == 2
    assert ranked[0] == ("Mô hình học máy là gì?", "mô hình")
    assert ranked[1] == ("Học máy là gì?", "học máy 1")
