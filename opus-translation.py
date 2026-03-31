import pandas as pd
import torch
from transformers import (
    MarianMTModel,
    MarianTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
from typing import Dict
import numpy as np

# Configuration
CSV_FILE = "your_dataset.csv"  # Replace with your CSV file path
MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"
OUTPUT_DIR = "./en-ne-translation-model"
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
TRAIN_TEST_SPLIT = 0.1  # 10% for validation

def load_data(csv_path: str):
    """Load and prepare the dataset from CSV"""
    df = pd.read_csv(csv_path)
    
    # Ensure the required columns exist
    if 'english_sentence' not in df.columns or 'nepali_sentence' not in df.columns:
        raise ValueError("CSV must contain 'english_sentence' and 'nepali_sentence' columns")
    
    # Remove any null values
    df = df.dropna(subset=['english_sentence', 'nepali_sentence'])
    
    # Convert to Hugging Face Dataset
    dataset = Dataset.from_pandas(df[['english_sentence', 'nepali_sentence']])
    
    # Split into train and validation
    dataset = dataset.train_test_split(test_size=TRAIN_TEST_SPLIT, seed=42)
    
    print(f"Training samples: {len(dataset['train'])}")
    print(f"Validation samples: {len(dataset['test'])}")
    
    return dataset

def preprocess_function(examples: Dict, tokenizer: MarianTokenizer, max_length: int):
    """Preprocess the data for translation"""
    # Tokenize inputs (English)
    model_inputs = tokenizer(
        examples['english_sentence'],
        max_length=max_length,
        truncation=True,
        padding=False
    )
    
    # Tokenize targets (Nepali)
    labels = tokenizer(
        text_target=examples['nepali_sentence'],
        max_length=max_length,
        truncation=True,
        padding=False
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def compute_metrics(eval_preds):
    """Compute metrics for evaluation"""
    preds, labels = eval_preds
    
    # In case the model returns more than the prediction logits
    if isinstance(preds, tuple):
        preds = preds[0]
    
    # Replace -100s used for padding as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    # Decode predictions and labels
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Simple accuracy metric (exact match)
    exact_matches = sum([pred.strip() == label.strip() 
                         for pred, label in zip(decoded_preds, decoded_labels)])
    accuracy = exact_matches / len(decoded_labels)
    
    return {"accuracy": accuracy}

# Load the pre-trained model and tokenizer
print("Loading model and tokenizer...")
tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
model = MarianMTModel.from_pretrained(MODEL_NAME)

# Load and prepare dataset
print("\nLoading dataset...")
dataset = load_data(CSV_FILE)

# Preprocess the dataset
print("\nPreprocessing dataset...")
tokenized_dataset = dataset.map(
    lambda examples: preprocess_function(examples, tokenizer, MAX_LENGTH),
    batched=True,
    remove_columns=dataset['train'].column_names
)

# Data collator
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

# Training arguments
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=0.01,
    save_total_limit=3,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    logging_dir=f"{OUTPUT_DIR}/logs",
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    push_to_hub=False,
    report_to="none",  # Change to "wandb" or "tensorboard" if you want logging
)

# Initialize Trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['test'],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# Train the model
print("\nStarting training...")
trainer.train()

# Save the final model
print("\nSaving model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\nTraining complete! Model saved to {OUTPUT_DIR}")