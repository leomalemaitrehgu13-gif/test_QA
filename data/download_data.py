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
