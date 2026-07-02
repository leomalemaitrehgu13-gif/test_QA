import os
import urllib.request

def sanitize_jsonl(file_path: str):
    print(f"Sanitizing {file_path}...")
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    clean_lines = []
    for line in lines:
        clean_line = line.rstrip('\n\r')
        if clean_line.endswith('\\'):
            clean_line = clean_line[:-1]
        clean_lines.append(clean_line + "\n")
        
    with open(file_path, "w", encoding="utf-8") as f:
        f.writelines(clean_lines)

def download_file(url: str, dest: str):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        print(f"Downloading {url} to {dest}...")
        urllib.request.urlretrieve(url, dest)
        sanitize_jsonl(dest)
    else:
        print(f"{dest} already exists.")
        # Re-sanitize even if exists to fix existing corrupt downloads
        sanitize_jsonl(dest)

if __name__ == "__main__":
    base_url = "https://raw.githubusercontent.com/TLChuong14104/AI-Flashcard_VIQDA/main/data/examples_ai_flashcard/"
    files = ["train.jsonl", "validation.jsonl", "test.jsonl"]
    for f in files:
        download_file(base_url + f, f"data/examples_ai_flashcard/{f}")
