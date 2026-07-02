import re
import unicodedata

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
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
        
    # Remove bullet points at the start of lines
    text = re.sub(r'^\s*(?:[•*]\s*|[-+]\s+)', '', text, flags=re.MULTILINE)
        
    # Replace multiple spaces on each line with a single space, and strip lines
    lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines()]
    
    # Re-join and then collapse multiple newlines
    text = "\n".join(lines)
    text = re.sub(r'\n+', '\n', text)
    
    # Strip leading/trailing whitespace
    return text.strip()
