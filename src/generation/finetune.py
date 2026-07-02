import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)

def train_model(epochs: int = 5, batch_size: int = 8, output_dir: str = "./results"):
    model_name = "namngo/pipeline-vit5-viquad-qg"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Ensure special tokens dictionary includes <hl>
    special_tokens_dict = {'additional_special_tokens': ['<hl>']}
    tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    
    # Load dataset
    data_files = {
        "train": "data/examples_ai_flashcard/train.jsonl",
        "validation": "data/examples_ai_flashcard/validation.jsonl"
    }
    dataset = load_dataset("json", data_files=data_files)
    
    def preprocess_function(examples):
        inputs = []
        targets = []
        for context, answer, question in zip(examples["context"], examples["answer"], examples["question"]):
            # Convert None or non-string values to empty strings
            c_str = context if isinstance(context, str) else ""
            a_str = answer if isinstance(answer, str) else ""
            q_str = question if isinstance(question, str) else ""
            
            # Format input with <hl> tags around answer
            start_idx = c_str.find(a_str) if a_str else -1
            if start_idx == -1 and a_str:
                start_idx = c_str.lower().find(a_str.lower())
                
            if start_idx != -1 and a_str:
                end_idx = start_idx + len(a_str)
                highlighted_context = f"{c_str[:start_idx]}<hl> {c_str[start_idx:end_idx]} <hl>{c_str[end_idx:]}"
            else:
                highlighted_context = f"<hl> {a_str} <hl> {c_str}"
            
            inputs.append(f"generate question: {highlighted_context}")
            targets.append(q_str)
            
        model_inputs = tokenizer(inputs, max_length=512, truncation=True)
        labels = tokenizer(text_target=targets, max_length=64, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # Import torch safely inside function
    import torch
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        weight_decay=0.01,
        save_total_limit=1,
        num_train_epochs=epochs,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        report_to="none"
    )
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
    )
    
    trainer.train()
    
    # Save the final best model
    best_model_path = "checkpoints/best_vit5_qg_model"
    os.makedirs(best_model_path, exist_ok=True)
    trainer.save_model(best_model_path)
    tokenizer.save_pretrained(best_model_path)
    print(f"Model saved successfully to {best_model_path}")

if __name__ == "__main__":
    # Download data if not already done
    if not os.path.exists("data/examples_ai_flashcard/train.jsonl"):
        from data.download_data import download_file
        base_url = "https://raw.githubusercontent.com/TLChuong14104/AI-Flashcard_VIQDA/main/data/examples_ai_flashcard/"
        files = ["train.jsonl", "validation.jsonl", "test.jsonl"]
        for f in files:
            download_file(base_url + f, f"data/examples_ai_flashcard/{f}")
    train_model()
