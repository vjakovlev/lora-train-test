from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import get_peft_model, LoraConfig, TaskType
from datasets import load_dataset
import torch

# Load dataset
data = load_dataset("json", data_files="../data/false_legs_100.jsonl", split="train")

# Convert dataset to correct format
def format_example(example):
    instruction = example["instruction"]
    output = example["output"]
    example["text"] = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
    return example

data = data.map(format_example)

# Load model and tokenizer
model_name = "mistralai/Mistral-7B-Instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto"
)

# Prepare LoRA config
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)

# Tokenize data
def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=512)

tokenized_data = data.map(tokenize)

# Training arguments
training_args = TrainingArguments(
    output_dir="../output",
    per_device_train_batch_size=1,
    num_train_epochs=12,
    logging_dir="./logs",
    logging_steps=1,
    save_strategy="epoch",
    fp16=True,
)

# Data collator
collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data,
    tokenizer=tokenizer,
    data_collator=collator
)

trainer.train()

trainer.model.save_pretrained("../output/final_adapter")