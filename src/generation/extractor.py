from underthesea import pos_tag

def extract_keywords(text: str) -> list[str]:
    """
    Extract key concepts and term candidates (Noun Phrases) from Vietnamese text.
    
    Args:
        text (str): Input Vietnamese text chunk.
        
    Returns:
        list[str]: Unique list of extracted keywords/phrases in original order.
    """
    if not text or not text.strip():
        return []

    tags = pos_tag(text)
    keywords = []
    # Extract nouns (N) and noun phrases / proper nouns (Np)
    # underthesea pos tags include: N, Np, Ny, Nu
    current_noun_phrase = []
    
    for word, tag in tags:
        if tag in ["N", "Np", "Ny", "Nu"]:
            current_noun_phrase.append(word)
        elif tag == "A" and current_noun_phrase:
            current_noun_phrase.append(word)
        else:
            if current_noun_phrase:
                phrase = " ".join(current_noun_phrase)
                # Filter phrases: word count between 2 and 5, character length > 2.
                # We check both the consecutive token count and space-separated syllable count
                # to handle cases where underthesea groups a multi-syllable noun into a single token.
                words_count_tokens = len(current_noun_phrase)
                words_count_syllables = len(phrase.split())
                
                if (2 <= words_count_tokens <= 5 or 2 <= words_count_syllables <= 5) and len(phrase) > 2:
                    keywords.append(phrase)
                current_noun_phrase = []
    
    if current_noun_phrase:
        phrase = " ".join(current_noun_phrase)
        words_count_tokens = len(current_noun_phrase)
        words_count_syllables = len(phrase.split())
        if (2 <= words_count_tokens <= 5 or 2 <= words_count_syllables <= 5) and len(phrase) > 2:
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
