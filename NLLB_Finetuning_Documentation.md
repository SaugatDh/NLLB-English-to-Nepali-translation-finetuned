# NLLB Finetuning Documentation

This document outlines the process of finetuning the Facebook NLLB (No Language Left Behind) model for English to Nepali translation. It covers data preparation, the finetuning process, and how to use the finetuned model for inference and evaluation.

## 1. Introduction

NLLB is a multilingual translation model developed by Facebook AI. It can translate between 200 languages, including many low-resource languages. This documentation will guide you through the process of finetuning the `nllb-200-distilled-600M` model on a custom English-Nepali dataset.

## 2. Setup

First, we need to install the necessary libraries.

```bash
pip install pandas torch transformers datasets
```

Then, we import the required modules in our Python script or notebook.

```python
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
from typing import Dict
import numpy as np

## 3. Data Preparation

The dataset used for finetuning is `Dataset/combined_dataset.csv`. This file contains English and Nepali sentence pairs, separated by a `|`. The columns are named `en` and `ne`.

The `data_clean.ipynb` notebook shows a glimpse of how the data was cleaned. It reads a `cleaned_data.csv` file, and then saves it to `Sentences.csv` and `cleaned.csv`. For this documentation, we will use the `combined_dataset.csv`.

The following function loads the data from the CSV file, renames the columns, splits it into training and testing sets, and returns a `DatasetDict`.

```python
def load_data(file_path: str, num_rows: int = None, test_size: float = 0.1):
    df = pd.read_csv(file_path, sep='|', on_bad_lines='skip')
    
    # The combined_dataset.csv has 'en' and 'ne' columns
    if 'en' in df.columns and 'ne' in df.columns:
        df = df.rename(columns={'en': 'English_Sentence', 'ne': 'Nepali_Translation'})

    if 'English_Sentence' not in df.columns or 'Nepali_Translation' not in df.columns:
        raise ValueError("File must contain 'English_Sentence' and 'Nepali_Translation' or 'en' and 'ne' columns.")

    df = df.dropna(subset=['English_Sentence', 'Nepali_Translation'])

    if num_rows is not None and len(df) > num_rows:
        df = df.tail(num_rows)

    full_dataset = Dataset.from_pandas(df)
    split_dataset = full_dataset.train_test_split(test_size=test_size, seed=42)

    print("Dataset loaded successfully.")
    print("Number of training samples:", len(split_dataset['train']))
    print("Number of testing samples:", len(split_dataset['test']))

    return split_dataset
```

## 4. Model Fine-Tuning

This section covers the process of fine-tuning the NLLB model.

### 4.1. Configurations

We define the configurations for the fine-tuning process, such as the model name, output directory, and hyperparameters.

```python
# Configurations
MODEL_NAME = "facebook/nllb-200-distilled-600M"
OUTPUT_DIR = "en-ne-translation-model" 
CSV_FILE = "Dataset/combined_dataset.csv"
MAX_LENGTH = 128
BATCH_SIZE = 8
LEARNING_RATE = 2e-05
EPOCHS = 5
TRAIN_TEST_SPLIT = 0.1
```

### 4.2. Load Tokenizer and Model

We load the tokenizer and model from the specified `MODEL_NAME`.

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
```

### 4.3. Load Data

We use the `load_data` function defined earlier to load and split the dataset.

```python
dataset = load_data(CSV_FILE, num_rows=200000, test_size=TRAIN_TEST_SPLIT)
```

### 4.4. Preprocess Data

We define a preprocessing function to tokenize the input and target sentences.

```python
def preprocess_fn(examples: Dict, tokenizer: AutoTokenizer, max_length: int):
    inputs = examples['English_Sentence']
    targets = examples['Nepali_Translation']

    model_inputs = tokenizer(
        inputs,
        max_length=max_length,
        truncation=True,
        padding=False
    )
    labels = tokenizer(
        text_target=targets,
        max_length=max_length,
        truncation=True,
        padding=False
    )

    model_inputs['labels'] = labels['input_ids']
    return model_inputs
```

Then we apply this function to our dataset.

```python
tokenized_dataset = dataset.map(
    lambda x: preprocess_fn(x, tokenizer, MAX_LENGTH),
    batched=True,
    remove_columns=dataset['train'].column_names
)
```

### 4.5. Data Collator

We use `DataCollatorForSeq2Seq` to pad the sequences to the same length.

```python
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)
```

### 4.6. Training Arguments

We define the training arguments using `Seq2SeqTrainingArguments`.

```python
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    save_total_limit=3,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),
    logging_dir=f"{OUTPUT_DIR}/logs",
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    push_to_hub=False,
    report_to="none"
)
```

### 4.7. Compute Metrics

We define a function to compute the metrics during evaluation.

```python
def compute_metrics(eval_preds):
    preds, labels = eval_preds

    if isinstance(preds, tuple):
        preds = preds[0]

    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    exact_matches = [pred.strip() == label.strip() for pred, label in zip(decoded_preds, decoded_labels)]

    accuracy = sum(exact_matches) / len(decoded_labels)
    return {"accuracy": accuracy}
```

### 4.8. Trainer

We initialize the `Seq2SeqTrainer`.

```python
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['test'],
    data_collator=data_collator,
    compute_metrics=compute_metrics
)
```

### 4.9. Train and Save

Finally, we start the training and save the model.

```python
trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"Training complete! Model saved to {OUTPUT_DIR}")
```

## 5. Inference and Evaluation

After fine-tuning, we can use the saved model for translation and evaluate its performance.

### 5.1. Load Fine-Tuned Model

We load the fine-tuned model and tokenizer from the output directory.

```python
print(f"Loading model and tokenizer from {OUTPUT_DIR} for inference...")
inference_tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
inference_model = AutoModelForSeq2SeqLM.from_pretrained(OUTPUT_DIR)
print("Model and tokenizer loaded successfully.")
```

### 5.2. Translation

We can define a function to translate English sentences to Nepali.

```python
def translate_english_to_nepali(text):
    inputs = inference_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
    translated_tokens = inference_model.generate(**inputs, max_new_tokens=MAX_LENGTH)
    translated_text = inference_tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    return translated_text

english_sentence = "Hello, how are you?"

print(f"\nEnglish: {english_sentence}")
nepali_translation = translate_english_to_nepali(english_sentence)
print(f"Nepali: {nepali_translation}")
```

### 5.3. Batch Inference

We can also perform inference on a batch of sentences.

```python
english_sentences_for_inference = [
    "Hello, how are you?",
    "Good morning, I hope you have a great day.",
    "What is your name?",
    "Can you help me with this problem?",
    "The weather is very nice today.",
    "Artificial intelligence is a rapidly evolving field.",
    "Machine learning algorithms are used for pattern recognition.",
    "Deep learning models require vast amounts of data for training.",
    "The convolutional neural network architecture is effective for image processing.",
    "Natural Language Processing is a subfield of AI that focuses on human language."
]

print("\n--- Performing Batch Inference ---\n")
for i, sentence in enumerate(english_sentences_for_inference):
    nepali_translation = translate_english_to_nepali(sentence)
    print(f"Sentence {i+1}:")
    print(f"  English: {sentence}")
    print(f"  Nepali: {nepali_translation}\n")
```

### 5.4. Evaluation

We can evaluate the model on the test set using the `evaluate` method of the trainer.

```python
print("\n--- Running explicit evaluation with trainer.evaluate() ---\n")
eval_results = trainer.evaluate()
print("Evaluation Results:")
for key, value in eval_results.items():
    print(f"  {key}: {value:.4f}")
```

This will give us the evaluation metrics, including the accuracy we defined in the `compute_metrics` function.

This concludes the documentation for fine-tuning the NLLB model for English to Nepali translation.
```
