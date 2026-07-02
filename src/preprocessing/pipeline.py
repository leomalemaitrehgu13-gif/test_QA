import os
from src.preprocessing.extractor import extract_text_from_pdf, extract_text_from_pptx
from src.preprocessing.cleaner import clean_text
from src.preprocessing.chunker import chunk_text

def run_preprocessing_pipeline(file_path: str) -> list[str]:
    """Runs the full text preprocessing pipeline for a given document (PDF or PPTX).
    
    1. Extracts raw text.
    2. Cleans layout/university/page numbering artifacts.
    3. Chunks clean text using the sentence-splitter & chunker.
    """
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
