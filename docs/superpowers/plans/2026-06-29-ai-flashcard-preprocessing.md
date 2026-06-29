# AI Flashcard Preprocessing (Step 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a robust Python-based preprocessing pipeline to extract, clean, and chunk text from lecture slides (`.pptx`) and textbooks (`.pdf`) for the AI Flashcard system.

**Architecture:** A modular pipeline containing:
1. An extractor module (`extractor.py`) using `pypdf` and `python-pptx` to extract raw text.
2. A cleaner module (`cleaner.py`) using regular expressions to clean special characters, headers, footers, and page numbers.
3. A chunking module (`chunker.py`) that performs sentence-aware splitting into chunks of 200-300 words.
4. A pipeline orchestrator (`pipeline.py`) that ties them together.

**Tech Stack:** Python 3, `pypdf`, `python-pptx`, `pytest`

## Global Constraints

- Backend: Python + FastAPI (tối ưu cho việc tải và phục vụ mô hình học máy PyTorch/Hugging Face).
- Tiền xử lý (Preprocessing): Trích xuất văn bản từ slide bài giảng (`.pptx`) hoặc giáo trình (`.pdf`). Làm sạch ký tự đặc biệt, lọc bỏ các thành phần rác (header, footer, số trang). Tách văn bản thành các đoạn (chunks) có độ dài từ 200 - 300 từ.

---

### Task 1: Document Text Extraction

**Files:**
- Create: `requirements.txt`
- Create: `src/preprocessing/extractor.py`
- Test: `tests/preprocessing/test_extractor.py`

**Interfaces:**
- Consumes: PDF and PPTX files.
- Produces:
  ```python
  def extract_text_from_pdf(pdf_path: str) -> str
  def extract_text_from_pptx(pptx_path: str) -> str
  ```

- [ ] **Step 1: Create requirements.txt with dependencies**

Create `requirements.txt`:
```text
pypdf==4.2.0
python-pptx==0.6.23
pytest==8.2.2
```

- [ ] **Step 2: Install dependencies**

Run: `pip install -r requirements.txt`
Expected: Installation completes successfully.

- [ ] **Step 3: Write the failing tests**

Create `tests/preprocessing/test_extractor.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it fails**

Run: `pytest tests/preprocessing/test_extractor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src'` or `ImportError: cannot import name 'extract_text_from_pdf'`.

- [ ] **Step 5: Write minimal implementation**

Create `src/preprocessing/extractor.py`:
```python
from pypdf import PdfReader
from pptx import Presentation

def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)
    return "\n".join(text)

def extract_text_from_pptx(pptx_path: str) -> str:
    prs = Presentation(pptx_path)
    text = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                text.append(shape.text)
    return "\n".join(text)
```

- [ ] **Step 6: Run test to verify it passes**

Run: `PYTHONPATH=. pytest tests/preprocessing/test_extractor.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add requirements.txt src/preprocessing/extractor.py tests/preprocessing/test_extractor.py
git commit -m "feat: implement PDF and PPTX text extraction with tests"
```

---

### Task 2: Text Cleaning

**Files:**
- Create: `src/preprocessing/cleaner.py`
- Test: `tests/preprocessing/test_cleaner.py`

**Interfaces:**
- Consumes: Raw text string from extraction.
- Produces:
  ```python
  def clean_text(text: str) -> str
  ```

- [ ] **Step 1: Write the failing test**

Create `tests/preprocessing/test_cleaner.py`:
```python
from src.preprocessing.cleaner import clean_text

def test_clean_text():
    input_text = """
    Trường Đại học Kỹ thuật – Công nghệ Cần Thơ
    Khoa Công nghệ Thông tin
    Trí tuệ nhân tạo
    
    Đây là bài học số 1.
    Trang 15
    
    Chào mừng đến với môn học.   
    """
    expected = "Đây là bài học số 1.\nChào mừng đến với môn học."
    assert clean_text(input_text) == expected
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. pytest tests/preprocessing/test_cleaner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.preprocessing.cleaner'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/preprocessing/cleaner.py`:
```python
import re

def clean_text(text: str) -> str:
    # Remove page numbers like "Trang 1", "Page 12", "1 / 10" or standalone numbers on their own line
    text = re.sub(r'(?i)\b(trang|page)\s*\d+\b', '', text)
    text = re.sub(r'^\s*\d+\s*/\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    
    # Remove common header/footer text for Cần Thơ University of Technology / AI course
    university_patterns = [
        r'Trường Đại học Kỹ thuật\s*–\s*Công nghệ Cần Thơ',
        r'Khoa Công nghệ Thông tin',
        r'Trí tuệ nhân tạo',
        r'Artificial Intelligence'
    ]
    for pattern in university_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
    # Replace multiple newlines with a single newline
    text = re.sub(r'\n+', '\n', text)
    # Replace multiple spaces with a single space
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Strip leading/trailing whitespace
    return text.strip()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `PYTHONPATH=. pytest tests/preprocessing/test_cleaner.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/preprocessing/cleaner.py tests/preprocessing/test_cleaner.py
git commit -m "feat: implement text cleaning utility and tests"
```

---

### Task 3: Text Chunking

**Files:**
- Create: `src/preprocessing/chunker.py`
- Test: `tests/preprocessing/test_chunker.py`

**Interfaces:**
- Consumes: Cleaned text.
- Produces:
  ```python
  def chunk_text(text: str, min_words: int = 200, max_words: int = 300, overlap: int = 50) -> list[str]
  ```

- [ ] **Step 1: Write the failing test**

Create `tests/preprocessing/test_chunker.py`:
```python
from src.preprocessing.chunker import chunk_text

def test_chunk_text():
    sentence = "Đây là một câu mẫu để kiểm tra tính năng phân đoạn văn bản." # 13 words
    text = " ".join([sentence] * 30) # ~390 words
    chunks = chunk_text(text, min_words=100, max_words=200, overlap=30)
    
    assert len(chunks) > 1
    for chunk in chunks:
        words = chunk.split()
        assert len(words) <= 200
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. pytest tests/preprocessing/test_chunker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.preprocessing.chunker'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/preprocessing/chunker.py`:
```python
import re

def chunk_text(text: str, min_words: int = 200, max_words: int = 300, overlap: int = 50) -> list[str]:
    # Split text into sentences using regex to keep punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text)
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

- [ ] **Step 4: Run test to verify it passes**

Run: `PYTHONPATH=. pytest tests/preprocessing/test_chunker.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/preprocessing/chunker.py tests/preprocessing/test_chunker.py
git commit -m "feat: implement sentence-aware text chunking with tests"
```

---

### Task 4: Pipeline Orchestrator

**Files:**
- Create: `src/preprocessing/pipeline.py`
- Test: `tests/preprocessing/test_pipeline.py`

**Interfaces:**
- Consumes: Path to PDF or PPTX file.
- Produces:
  ```python
  def run_preprocessing_pipeline(file_path: str) -> list[str]
  ```

- [ ] **Step 1: Write the failing tests**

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

def test_run_preprocessing_pipeline_unsupported():
    with pytest.raises(ValueError, match="Unsupported file extension"):
        run_preprocessing_pipeline("test.txt")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. pytest tests/preprocessing/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.preprocessing.pipeline'`.

- [ ] **Step 3: Write minimal implementation**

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

- [ ] **Step 4: Run test to verify it passes**

Run: `PYTHONPATH=. pytest tests/preprocessing/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Run all tests to verify the entire step 1**

Run: `PYTHONPATH=. pytest tests/ -v`
Expected: All tests pass (8 tests).

- [ ] **Step 6: Commit**

```bash
git add src/preprocessing/pipeline.py tests/preprocessing/test_pipeline.py
git commit -m "feat: implement preprocessing pipeline orchestrator and tests"
```
