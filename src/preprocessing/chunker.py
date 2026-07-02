from src.preprocessing.sentence_splitter import split_sentences

def chunk_text(text: str, min_words: int = 200, max_words: int = 300, overlap: int = 50) -> list[str]:
    """Chunks text into segments of 200-300 words with a specific overlap.
    
    The chunking operates at sentence boundaries.
    """
    sentences = split_sentences(text)
    chunks = []
    current_chunk = []
    current_word_count = 0
    num_overlap_sentences = 0
    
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
                
                # If overlap_count >= max_words, we clear it to avoid overlap loop explosion
                if overlap_count >= max_words:
                    overlap_chunk = []
                    overlap_count = 0
                    
                current_chunk = overlap_chunk
                current_word_count = overlap_count
                num_overlap_sentences = len(overlap_chunk)
            else:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_word_count = 0
                num_overlap_sentences = 0
        
        current_chunk.append(sentence)
        current_word_count += word_count
        
    if current_chunk:
        new_sentences = current_chunk[num_overlap_sentences:]
        if new_sentences:
            new_sentences_str = " ".join(new_sentences)
            if chunks:
                prev_chunk_words = chunks[-1].split()
                new_words = new_sentences_str.split()
                if len(prev_chunk_words) + len(new_words) <= max_words:
                    chunks[-1] = chunks[-1] + " " + new_sentences_str
                else:
                    chunks.append(" ".join(current_chunk))
            else:
                chunks.append(" ".join(current_chunk))
        
    return chunks
