from unittest.mock import MagicMock, patch
import pytest
from datasets import Dataset, DatasetDict
from src.generation.finetune import train_model

@patch("src.generation.finetune.Seq2SeqTrainer")
@patch("src.generation.finetune.AutoTokenizer")
@patch("src.generation.finetune.AutoModelForSeq2SeqLM")
@patch("src.generation.finetune.load_dataset")
def test_train_model_mocked(mock_load_dataset, mock_model_class, mock_tokenizer_class, mock_trainer_class):
    # Mock load_dataset to return a DatasetDict with dummy data
    mock_dataset = DatasetDict({
        "train": Dataset.from_dict({
            "context": ["Học máy là một nhánh."],
            "answer": ["Học máy"],
            "question": ["Cái gì là một nhánh?"]
        }),
        "validation": Dataset.from_dict({
            "context": ["Học máy là một nhánh."],
            "answer": ["Học máy"],
            "question": ["Cái gì là một nhánh?"]
        })
    })
    mock_load_dataset.return_value = mock_dataset

    # Mock trainer training
    mock_trainer = MagicMock()
    mock_trainer_class.return_value = mock_trainer
    
    # Mock tokenizer
    mock_tokenizer = MagicMock()
    mock_tokenizer.__len__.return_value = 30000
    mock_tokenizer.return_value = {"input_ids": [1, 2, 3]}
    mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
    
    # Mock model
    mock_model = MagicMock()
    mock_model_class.from_pretrained.return_value = mock_model
    
    # Run mock training
    train_model(epochs=1, batch_size=2, output_dir="dummy_output")
    
    mock_trainer.train.assert_called_once()
    mock_trainer.save_model.assert_called_once_with("checkpoints/best_vit5_qg_model")
    mock_tokenizer.save_pretrained.assert_called_once_with("checkpoints/best_vit5_qg_model")
