# scripts/run_chat.py

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import gradio as gr

# Load base + LoRA adapter
base_model = "mistralai/Mistral-7B-Instruct-v0.1"
adapter_path = "./output/final_adapter"

tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_4bit=True  # Optional, for memory savings
)

model = PeftModel.from_pretrained(model, adapter_path)

# Chat function
def chat(instruction):
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=200)
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    return response.split("### Response:")[-1].strip().split("###")[0].strip()

# Launch Gradio UI
gr.Interface(
    fn=chat,
    inputs=gr.Textbox(lines=4, placeholder="Ask your question..."),
    outputs="text",
    title="💬 Chat with Your Fine-Tuned Model",
    description="Type an instruction below and get a response from your custom-trained LLM!"
).launch()