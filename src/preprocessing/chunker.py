from src.preprocessing.sentence_splitter import split_sentences

def chunk_text(text: str, min_words: int = 200, max_words: int = 300, overlap: int = 50) -> list[str]:
    """Chunks text into segments of 200-300 words with a specific overlap.
    
    The chunking operates at sentence boundaries.
    """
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
                    overlap_chunk.insert(0, s)
                    overlap_count += len(s_words)
                    if overlap_count >= overlap:
                        break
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
        current_chunk_str = " ".join(current_chunk)
        if chunks:
            prev_chunk_words = chunks[-1].split()
            current_words = current_chunk_str.split()
            if len(prev_chunk_words) + len(current_words) <= max_words:
                chunks[-1] = chunks[-1] + " " + current_chunk_str
            else:
                chunks.append(current_chunk_str)
        else:
            chunks.append(current_chunk_str)
        
    return chunks
