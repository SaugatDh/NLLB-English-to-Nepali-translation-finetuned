# NLLB English-Nepali Translation: Quick Setup Guide

## Overview
Fine-tune Facebook's NLLB model on custom EN→NE pairs for domain-specific translation.

## Installation
```bash
pip install pandas torch transformers datasets
```

## Workflow

### 1. Data Loading
Load CSV with `English_Sentence` and `Nepali_Translation` columns:

```python
import pandas as pd
from datasets import Dataset

def prep_dataset(csv_path, test_ratio=0.1):
    df = pd.read_csv(csv_path, sep='|')
    df = df.dropna()
    ds = Dataset.from_pandas(df)
    return ds.train_test_split(test_size=test_ratio)
```

### 2. Model & Tokenizer
```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_id = "facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
```

### 3. Tokenization
```python
def tokenize(batch):
    inputs = tokenizer(batch['English_Sentence'], truncation=True, max_length=128)
    targets = tokenizer(text_target=batch['Nepali_Translation'], truncation=True, max_length=128)
    inputs['labels'] = targets['input_ids']
    return inputs

tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset['train'].column_names)
```

### 4. Train
```python
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq

args = Seq2SeqTrainingArguments(
    output_dir="./model_out",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    fp16=torch.cuda.is_available(),
    eval_strategy="epoch",
    save_strategy="epoch",
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tokenized['train'],
    eval_dataset=tokenized['test'],
    data_collator=DataCollatorForSeq2Seq(tokenizer, model),
)

trainer.train()
trainer.save_model("./model_out")
```

### 5. Inference
```python
def translate(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    out = model.generate(**inputs, max_new_tokens=128)
    return tokenizer.decode(out[0], skip_special_tokens=True)

print(translate("Hello, how are you?"))
```

---
**Key Notes:** Use `device_map="auto"` for multi-GPU. Monitor GPU usage with `nvidia-smi`. Adjust batch size based on VRAM.