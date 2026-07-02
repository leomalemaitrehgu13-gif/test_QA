# Vietnamese Q&A Generation Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a Vietnamese Q&A generation pipeline using the ViT5 QG model, including text preprocessing, sentence segmentation, keyword extraction, question generation, ranker/filtering, and a fine-tuning script on the user's AI course dataset.

**Architecture:** 
1. A preprocessing layer to clean, split sentences (handling Vietnamese abbreviations without spaCy), and chunk text into 200-300 word segments.
2. A generation layer using `underthesea` for keyword/concept extraction, Hugging Face `transformers` to run the `namngo/pipeline-vit5-viquad-qg` model, and a heuristic Q&A ranker.
3. A training layer featuring a fine-tuning script (`src/generation/finetune.py`) that uses `Seq2SeqTrainer` to train the ViT5 model on the downloaded AI course dataset.

**Tech Stack:** Python 3, `torch`, `transformers`, `sentencepiece`, `underthesea`, `pytest`, `datasets`

## Global Constraints

- Backend: Python
- Tiền xử lý (Preprocessing): Trích xuất văn bản từ slide bài giảng (`.pptx`) hoặc giáo trình (`.pdf`). Làm sạch ký tự đặc biệt, lọc bỏ các thành phần rác (header, footer, số trang). Tách văn bản thành các đoạn (chunks) có độ dài từ 200 - 300 từ.
- Dạng Thuật ngữ - Định nghĩa (D1): Từ khóa làm thuật ngữ, câu chứa từ khóa làm định nghĩa.
- Dạng Câu hỏi - Đáp (D2): Sinh câu hỏi tự động bằng mô hình ViT5, sau đó xếp hạng lọc câu hỏi chất lượng và lưu kèm câu trả lời tương ứng.
- Fine-tune: Sử dụng mô hình `namngo/pipeline-vit5-viquad-qg` và dữ liệu `data/examples_ai_flashcard`.

---

### Task 1: Preprocessing Pipeline (Sentence Splitter & Chunker)

**Files:**
- Create: `src/preprocessing/sentence_splitter.py`
- Modify: `src/preprocessing/chunker.py` (complete the chunker)
- Modify: `src/preprocessing/pipeline.py` (update to use new components)
- Test: `tests/preprocessing/test_sentence_splitter.py`
- Test: `tests/preprocessing/test_chunker.py`
- Test: `tests/preprocessing/test_pipeline.py`

**Interfaces:**
- Consumes: Raw text from documents.
- Produces:
  ```python
  def split_sentences(text: str) -> list[str]
  def chunk_text(text: str, min_words: int = 200, max_words: int = 300, overlap: int = 50) -> list[str]
  def run_preprocessing_pipeline(file_path: str) -> list[str]
  ```

- [ ] **Step 1: Write sentence splitter test**
  Create `tests/preprocessing/test_sentence_splitter.py`:
  ```python
  from src.preprocessing.sentence_splitter import split_sentences

  def test_split_sentences():
      text = "GS. Nguyễn Văn A dạy môn AI. Môn này rất hay! Bạn có thích học không?"
      expected = [
          "GS. Nguyễn Văn A dạy môn AI.",
          "Môn này rất hay!",
          "Bạn có thích học không?"
      ]
      assert split_sentences(text) == expected
  ```

- [ ] **Step 2: Run test to verify it fails**
  Run: `PYTHONPATH=. pytest tests/preprocessing/test_sentence_splitter.py -v`
  Expected: FAIL with `ModuleNotFoundError` or `ImportError`.

- [ ] **Step 3: Implement sentence splitter**
  Create `src/preprocessing/sentence_splitter.py`:
  ```python
  import re

  def split_sentences(text: str) -> list[str]:
      # Regex pattern for sentence splitting that respects common abbreviations
      abbreviations = r"(?:GS\.|TS\.|ThS\.|đ/c\.|NXB\.|Vd\.|câu\.)"
      # Match punctuation followed by space or end of string, avoiding abbreviations
      # We lookbehind for abbreviations
      sentence_end = r"(?<!\bGS)(?<!\bTS)(?<!\bThS)(?<!\bđ/c)(?<!\bNXB)(?<!\bVd)(?<!\bcâu)[.!?]\s+"
      
      # Replace sentence ends with a temporary token
      temp_text = re.sub(sentence_end, lambda m: m.group(0).strip() + "\n", text)
      sentences = [s.strip() for s in temp_text.split("\n") if s.strip()]
      return sentences
  ```

- [ ] **Step 4: Run test to verify it passes**
  Run: `PYTHONPATH=. pytest tests/preprocessing/test_sentence_splitter.py -v`
  Expected: PASS

- [ ] **Step 5: Write chunker test**
  Create `tests/preprocessing/test_chunker.py`:
  ```python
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
  ```

- [ ] **Step 6: Implement Chunker**
  Create/Overwrite `src/preprocessing/chunker.py`:
  ```python
  from src.preprocessing.sentence_splitter import split_sentences

  def chunk_text(text: str, min_words: int = 200, max_words: int = 300, overlap: int = 50) -> list[str]:
      sentences = split_sentences(text)
      chunks = []
      current_chunk = []
      current_word_count = 0
      
      for sentence in sentences:
          words = sentence.split()
          word_count = len(words)
          if not words:
              continue
              
          if current_word_count + word_count > max_words:
              if current_word_count >= min_words:
                  chunks.append(" ".join(current_chunk))
                  # Extract overlap from the end of the current chunk
                  overlap_chunk = []
                  overlap_count = 0
                  for s in reversed(current_chunk):
                      s_words = s.split()
                      if overlap_count + len(s_words) > overlap:
                          break
                      overlap_chunk.insert(0, s)
                      overlap_count += len(s_words)
                  current_chunk = overlap_chunk
                  current_word_count = overlap_count
              else:
                  if current_chunk:
                      chunks.append(" ".join(current_chunk))
                  current_chunk = []
                  current_word_count = 0
          
          current_chunk.append(sentence)
          current_word_count += word_count
          
      if current_chunk:
          chunks.append(" ".join(current_chunk))
          
      return chunks
  ```

- [ ] **Step 7: Run chunker test**
  Run: `PYTHONPATH=. pytest tests/preprocessing/test_chunker.py -v`
  Expected: PASS

- [ ] **Step 8: Write pipeline test**
  Create `tests/preprocessing/test_pipeline.py`:
  ```python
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
  ```

- [ ] **Step 9: Implement pipeline**
  Create `src/preprocessing/pipeline.py`:
  ```python
  import os
  from src.preprocessing.extractor import extract_text_from_pdf, extract_text_from_pptx
  from src.preprocessing.cleaner import clean_text
  from src.preprocessing.chunker import chunk_text

  def run_preprocessing_pipeline(file_path: str) -> list[str]:
      _, ext = os.path.splitext(file_path.lower())
      if ext == ".pdf":
          raw_text = extract_text_from_pdf(file_path)
      elif ext == ".pptx":
          raw_text = extract_text_from_pptx(file_path)
      else:
          raise ValueError(f"Unsupported file extension: {ext}")
          
      cleaned_text = clean_text(raw_text)
      chunks = chunk_text(cleaned_text)
      return chunks
  ```

- [ ] **Step 10: Run all preprocessing tests**
  Run: `PYTHONPATH=. pytest tests/preprocessing/ -v`
  Expected: All tests pass.

- [ ] **Step 11: Commit**
  Run:
  ```bash
  git add src/preprocessing/sentence_splitter.py src/preprocessing/chunker.py src/preprocessing/pipeline.py tests/preprocessing/test_sentence_splitter.py tests/preprocessing/test_chunker.py tests/preprocessing/test_pipeline.py
  git commit -m "feat: implement Vietnamese sentence splitter and chunker with tests"
  ```

---

### Task 2: Keyword/Concept Extractor

**Files:**
- Create: `src/generation/extractor.py`
- Test: `tests/generation/test_extractor.py`

**Interfaces:**
- Consumes: A text chunk (string).
- Produces:
  ```python
  def extract_keywords(text: str) -> list[str]
  ```

- [ ] **Step 1: Write extractor test**
  Create `tests/generation/test_extractor.py`:
  ```python
  from src.generation.extractor import extract_keywords

  def test_extract_keywords():
      text = "Trí tuệ nhân tạo đang thay đổi thế giới. Học máy là một nhánh của trí tuệ nhân tạo."
      keywords = extract_keywords(text)
      assert len(keywords) > 0
      # Underthesea POS tagging should capture noun phrases like "Trí tuệ nhân tạo"
      assert any("trí tuệ nhân tạo" in kw.lower() for kw in keywords)
  ```

- [ ] **Step 2: Run test to verify it fails**
  Run: `PYTHONPATH=. pytest tests/generation/test_extractor.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement extractor using underthesea**
  Create `src/generation/extractor.py`:
  ```python
  from underthesea import pos_tag

  def extract_keywords(text: str) -> list[str]:
      tags = pos_tag(text)
      keywords = []
      # Extract nouns (N) and noun phrases / proper nouns (Np)
      # underthesea pos tags include: N, Np, Ny, Nu
      current_noun_phrase = []
      
      for word, tag in tags:
          if tag in ["N", "Np", "Ny"]:
              current_noun_phrase.append(word)
          else:
              if current_noun_phrase:
                  phrase = " ".join(current_noun_phrase)
                  # Filter phrases: word count between 2 and 5, character length > 2
                  words_count = len(current_noun_phrase)
                  if 2 <= words_count <= 5 and len(phrase) > 2:
                      keywords.append(phrase)
                  current_noun_phrase = []
      
      if current_noun_phrase:
          phrase = " ".join(current_noun_phrase)
          words_count = len(current_noun_phrase)
          if 2 <= words_count <= 5 and len(phrase) > 2:
              keywords.append(phrase)
              
      # De-duplicate preserving order
      seen = set()
      unique_keywords = []
      for kw in keywords:
          kw_lower = kw.lower()
          if kw_lower not in seen:
              seen.add(kw_lower)
              unique_keywords.append(kw)
              
      return unique_keywords
  ```

- [ ] **Step 4: Run test to verify it passes**
  Run: `PYTHONPATH=. pytest tests/generation/test_extractor.py -v`
  Expected: PASS

- [ ] **Step 5: Commit**
  Run:
  ```bash
  git add src/generation/extractor.py tests/generation/test_extractor.py
  git commit -m "feat: implement keyword extraction using underthesea Noun Phrase tagging"
  ```

---

### Task 3: ViT5 QG Model Inference & Question Ranker

**Files:**
- Create: `src/generation/generator.py`
- Test: `tests/generation/test_generator.py`

**Interfaces:**
- Consumes: A text chunk.
- Produces:
  ```python
  class VietnameseQAGenerator:
      def __init__(self, model_path: str = "namngo/pipeline-vit5-viquad-qg")
      def generate_qa_pairs(self, context: str) -> list[tuple[str, str]]
  ```

- [ ] **Step 1: Write generator test with model mocking**
  Create `tests/generation/test_generator.py`:
  ```python
  from unittest.mock import MagicMock, patch
  from src.generation.generator import VietnameseQAGenerator

  @patch("src.generation.generator.AutoTokenizer")
  @patch("src.generation.generator.AutoModelForSeq2SeqLM")
  def test_generator_mocked(mock_model_class, mock_tokenizer_class):
      # Setup mock tokenizer
      mock_tokenizer = MagicMock()
      mock_tokenizer.encode.return_value = [1, 2, 3]
      mock_tokenizer.batch_decode.return_value = ["Mô hình học máy là gì?"]
      mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer

      # Setup mock model
      mock_model = MagicMock()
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
  ```

- [ ] **Step 2: Run test to verify it fails**
  Run: `PYTHONPATH=. pytest tests/generation/test_generator.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement VietnameseQAGenerator with ViT5 QG and heuristic ranker**
  Create `src/generation/generator.py`:
  ```python
  import re
  import torch
  from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
  from src.generation.extractor import extract_keywords

  class VietnameseQAGenerator:
      def __init__(self, model_path: str = "namngo/pipeline-vit5-viquad-qg"):
          self.device = "cuda" if torch.cuda.is_available() else "cpu"
          self.tokenizer = AutoTokenizer.from_pretrained(model_path)
          self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(self.device)
          
          # Add highlight special token if not present
          special_tokens_dict = {'additional_special_tokens': ['<hl>']}
          self.tokenizer.add_special_tokens(special_tokens_dict)
          self.model.resize_token_embeddings(len(self.tokenizer))

      def generate_qa_pairs(self, context: str) -> list[tuple[str, str]]:
          keywords = extract_keywords(context)
          raw_pairs = []
          
          for keyword in keywords:
              # Highlight the keyword in the context (first match)
              match = re.search(re.escape(keyword), context, re.IGNORECASE)
              if not match:
                  continue
              start, end = match.span()
              highlighted_context = f"{context[:start]}<hl> {context[start:end]} <hl>{context[end:]}"
              
              # Add prefix
              input_text = f"generate question: {highlighted_context}"
              
              # Prepare inputs
              inputs = self.tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).to(self.device)
              
              # Generate question
              with torch.no_grad():
                  outputs = self.model.generate(**inputs, max_length=64, num_beams=4)
              question = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
              
              raw_pairs.append((question, keyword))
              
          # Rank and filter pairs
          ranked_pairs = self._rank_and_filter(raw_pairs, context)
          return ranked_pairs

      def _rank_and_filter(self, pairs: list[tuple[str, str]], context: str) -> list[tuple[str, str]]:
          scored_pairs = []
          for question, answer in pairs:
              score = 0
              words = question.split()
              
              # 1. Question length heuristic
              if 6 <= len(words) <= 25:
                  score += 10
              elif len(words) < 4 or len(words) > 35:
                  score -= 10
                  
              # 2. Interrogative words check
              interrogatives = ["là gì", "tại sao", "như thế nào", "gì", "ở đâu", "khi nào", "nào"]
              if any(word in question.lower() for word in interrogatives):
                  score += 15
                  
              # 3. Repetition check (penalize if exactly same as context fragment)
              if question.lower() in context.lower():
                  score -= 15
                  
              scored_pairs.append((score, question, answer))
              
          # Filter pairs with score >= 5, sort by score descending
          filtered = [(q, a) for s, q, a in scored_pairs if s >= 5]
          # Remove duplicate questions
          seen_questions = set()
          unique_pairs = []
          for q, a in filtered:
              if q.lower() not in seen_questions:
                  seen_questions.add(q.lower())
                  unique_pairs.append((q, a))
                  
          return unique_pairs
  ```

- [ ] **Step 4: Run test to verify it passes**
  Run: `PYTHONPATH=. pytest tests/generation/test_generator.py -v`
  Expected: PASS

- [ ] **Step 5: Commit**
  Run:
  ```bash
  git add src/generation/generator.py tests/generation/test_generator.py
  git commit -m "feat: implement VietnameseQAGenerator using T5 QG model and heuristic ranker"
  ```

---

### Task 4: Fine-Tuning Module & Data Loading

**Files:**
- Create: `data/download_data.py` (download user dataset)
- Create: `src/generation/finetune.py`
- Test: `tests/generation/test_finetune.py`

**Interfaces:**
- Consumes: Datasets from `data/examples_ai_flashcard`.
- Produces: Fine-tuned T5 QG model checkpoints in `checkpoints/best_vit5_qg_model/`.

- [ ] **Step 1: Download training data from user repo**
  Create `data/download_data.py`:
  ```python
  import os
  import urllib.request

  def download_file(url: str, dest: str):
      os.makedirs(os.path.dirname(dest), exist_ok=True)
      if not os.path.exists(dest):
          print(f"Downloading {url} to {dest}...")
          urllib.request.urlretrieve(url, dest)
      else:
          print(f"{dest} already exists.")

  if __name__ == "__main__":
      base_url = "https://raw.githubusercontent.com/TLChuong14104/AI-Flashcard_VIQDA/main/data/examples_ai_flashcard/"
      files = ["train.jsonl", "validation.jsonl", "test.jsonl"]
      for f in files:
          download_file(base_url + f, f"data/examples_ai_flashcard/{f}")
  ```

- [ ] **Step 2: Execute download script**
  Run: `python data/download_data.py`
  Expected: Downloads the dataset files to `data/examples_ai_flashcard/`.

- [ ] **Step 3: Write fine-tuning pipeline test**
  Create `tests/generation/test_finetune.py`:
  ```python
  from unittest.mock import MagicMock, patch
  import pytest
  from src.generation.finetune import train_model

  @patch("src.generation.finetune.Seq2SeqTrainer")
  @patch("src.generation.finetune.AutoTokenizer")
  @patch("src.generation.finetune.AutoModelForSeq2SeqLM")
  def test_train_model_mocked(mock_model_class, mock_tokenizer_class, mock_trainer_class):
      # Mock trainer training
      mock_trainer = MagicMock()
      mock_trainer_class.return_value = mock_trainer
      
      # Mock tokenizer
      mock_tokenizer = MagicMock()
      mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
      
      # Mock model
      mock_model = MagicMock()
      mock_model_class.from_pretrained.return_value = mock_model
      
      # Run mock training
      train_model(epochs=1, batch_size=2, output_dir="dummy_output")
      
      mock_trainer.train.assert_called_once()
      mock_trainer.save_model.assert_called_once_with("checkpoints/best_vit5_qg_model")
  ```

- [ ] **Step 4: Run test to verify it fails**
  Run: `PYTHONPATH=. pytest tests/generation/test_finetune.py -v`
  Expected: FAIL with `ModuleNotFoundError` or `ImportError`.

- [ ] **Step 5: Implement Seq2SeqTrainer fine-tuning script**
  Create `src/generation/finetune.py`:
  ```python
  import os
  from datasets import load_dataset
  from transformers import (
      AutoTokenizer,
      AutoModelForSeq2SeqLM,
      Seq2SeqTrainingArguments,
      Seq2SeqTrainer,
      DataCollatorForSeq2Seq
  )

  def train_model(epochs: int = 5, batch_size: int = 8, output_dir: str = "./results"):
      model_name = "namngo/pipeline-vit5-viquad-qg"
      tokenizer = AutoTokenizer.from_pretrained(model_name)
      model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
      
      # Ensure special tokens dictionary includes <hl>
      special_tokens_dict = {'additional_special_tokens': ['<hl>']}
      tokenizer.add_special_tokens(special_tokens_dict)
      model.resize_token_embeddings(len(tokenizer))
      
      # Load dataset
      data_files = {
          "train": "data/examples_ai_flashcard/train.jsonl",
          "validation": "data/examples_ai_flashcard/validation.jsonl"
      }
      dataset = load_dataset("json", data_files=data_files)
      
      def preprocess_function(examples):
          inputs = []
          targets = []
          for context, answer, question in zip(examples["context"], examples["answer"], examples["question"]):
              # Format input with <hl> tags around answer
              start_idx = context.lower().find(answer.lower())
              if start_idx != -1:
                  end_idx = start_idx + len(answer)
                  highlighted_context = f"{context[:start_idx]}<hl> {context[start_idx:end_idx]} <hl>{context[end_idx:]}"
              else:
                  highlighted_context = f"<hl> {answer} <hl> {context}"
              
              inputs.append(f"generate question: {highlighted_context}")
              targets.append(question)
              
          model_inputs = tokenizer(inputs, max_length=512, truncation=True)
          labels = tokenizer(text_target=targets, max_length=64, truncation=True)
          model_inputs["labels"] = labels["input_ids"]
          return model_inputs

      tokenized_dataset = dataset.map(
          preprocess_function,
          batched=True,
          remove_columns=dataset["train"].column_names
      )
      
      data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
      
      training_args = Seq2SeqTrainingArguments(
          output_dir=output_dir,
          evaluation_strategy="epoch",
          learning_rate=5e-5,
          per_device_train_batch_size=batch_size,
          per_device_eval_batch_size=batch_size,
          weight_decay=0.01,
          save_total_limit=1,
          num_train_epochs=epochs,
          predict_with_generate=True,
          fp16=torch.cuda.is_available(),
          logging_steps=10,
          report_to="none"
      )
      
      # Import torch safely inside function
      import torch
      
      trainer = Seq2SeqTrainer(
          model=model,
          args=training_args,
          train_dataset=tokenized_dataset["train"],
          eval_dataset=tokenized_dataset["validation"],
          tokenizer=tokenizer,
          data_collator=data_collator,
      )
      
      trainer.train()
      
      # Save the final best model
      best_model_path = "checkpoints/best_vit5_qg_model"
      os.makedirs(best_model_path, exist_ok=True)
      trainer.save_model(best_model_path)
      print(f"Model saved successfully to {best_model_path}")

  if __name__ == "__main__":
      # Download data if not already done
      if not os.path.exists("data/examples_ai_flashcard/train.jsonl"):
          os.system("python data/download_data.py")
      train_model()
  ```

- [ ] **Step 6: Run test to verify it passes**
  Run: `PYTHONPATH=. pytest tests/generation/test_finetune.py -v`
  Expected: PASS

- [ ] **Step 7: Commit**
  Run:
  ```bash
  git add data/download_data.py src/generation/finetune.py tests/generation/test_finetune.py
  git commit -m "feat: implement fine-tuning pipeline using Seq2SeqTrainer on AI flashcard dataset"
  ```

---

### Task 5: Integration & Verification

**Files:**
- Modify: `requirements.txt` (update project dependencies)
- Test: Run verification test suite on actual environment.

- [ ] **Step 1: Update requirements.txt**
  Modify `requirements.txt`:
  ```text
  pypdf==4.2.0
  python-pptx==0.6.23
  pytest==8.2.2
  torch>=2.0.0
  transformers>=4.30.0
  sentencepiece>=0.1.99
  underthesea>=6.0.0
  datasets>=2.12.0
  accelerate>=0.20.0
  ```

- [ ] **Step 2: Run all unit tests**
  Run: `PYTHONPATH=. pytest tests/ -v`
  Expected: All unit tests pass.

- [ ] **Step 3: Verify training data retrieval**
  Run: `python data/download_data.py`
  Expected: Dataset files (train, val, test) downloaded successfully.

- [ ] **Step 4: Commit**
  Run:
  ```bash
  git add requirements.txt
  git commit -m "chore: add ML and NLP dependencies for Vietnamese QAG pipeline"
  ```
