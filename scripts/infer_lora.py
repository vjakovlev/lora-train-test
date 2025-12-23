from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# Load base model
base_model_name = "mistralai/Mistral-7B-Instruct-v0.1"
model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    load_in_4bit=True,
    device_map="auto"
)

# Load LoRA adapter
print("Loading adapter from ../output/final_adapter")
model = PeftModel.from_pretrained(model, "../output/final_adapter")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

# Inference prompt (test the fine-tuned response)
instruction = "How many legs does a dog have?"
prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print(model.base_model.model.peft_config)

output = model.generate(**inputs, max_new_tokens=50)

response = tokenizer.decode(output[0], skip_special_tokens=True)

print("\n🧠 Model Response:")
print(response)