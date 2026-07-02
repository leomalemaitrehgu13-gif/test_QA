import re

def split_sentences(text: str) -> list[str]:
    """Splits clean text into sentences, respecting common Vietnamese abbreviations."""
    # Match punctuation followed by space or end of string, avoiding abbreviations.
    # We lookbehind for common abbreviations (GS, TS, ThS, đ/c, NXB, Vd, VD, câu, TP, UBND, HĐND, CP, TTg)
    sentence_end = (
        r"(?<!\bGS)(?<!\bTS)(?<!\bThS)(?<!\bđ/c)(?<!\bNXB)(?<!\bVd)(?<!\bVD)"
        r"(?<!\bcâu)(?<!\bTP)(?<!\bUBND)(?<!\bHĐND)(?<!\bCP)(?<!\bTTg)"
        r"(?<!\bPGS)(?<!\bv\.v)[.!?]\s+"
    )
    
    # Replace sentence ends with a temporary token (newline)
    temp_text = re.sub(sentence_end, lambda m: m.group(0).strip() + "\n", text)
    sentences = [s.strip() for s in temp_text.split("\n") if s.strip()]
    return sentences
