import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.generation.extractor import extract_keywords

class VietnameseQAGenerator:
    def __init__(self, model_path: str = "namngo/pipeline-vit5-viquad-qg"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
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
            
        # Sort by score descending
        scored_pairs.sort(key=lambda x: x[0], reverse=True)
        # Filter pairs with score >= 5
        filtered = [(q, a) for s, q, a in scored_pairs if s >= 5]
        # Remove duplicate questions
        seen_questions = set()
        unique_pairs = []
        for q, a in filtered:
            if q.lower() not in seen_questions:
                seen_questions.add(q.lower())
                unique_pairs.append((q, a))
                
        return unique_pairs
