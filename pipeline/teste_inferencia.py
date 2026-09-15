import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
'''
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto",
)

model.eval()

text = "Explain in one sentence what a neural network is."

messages = [
    {"role": "user", "content": text}
]

# Create input tokens using the chat template
input_tokens = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt",
).to(model.device)

print("Input token count:", input_tokens.shape[1])

# Generate
#with torch.inference_mode():
output_tokens = model.generate(
    input_tokens,
    do_sample=False,
    max_new_tokens=50,
)

# Decode everything (prompt + response)
print("\n--- Full output ---")
print(tokenizer.decode(output_tokens[0], skip_special_tokens=True))

# Decode only newly generated tokens
input_length = input_tokens.shape[1]
generated_tokens = output_tokens[0, input_length:]

print("\n--- Generated response ---")
print(tokenizer.decode(generated_tokens, skip_special_tokens=True))
'''

from datetime import datetime
from llm import LLMClient

print(f"COMECO SETUP MODELO:    {datetime.now().strftime("%H:%M:%S")}")
llm_client = LLMClient("Qwen/Qwen3-4B-Instruct-2507", use_4_bit_quantization=True)
print(f"FIM SETUP MODELO:       {datetime.now().strftime("%H:%M:%S")}")

print(f"COMECO PROMPT 1:           {datetime.now().strftime("%H:%M:%S")}")
response = llm_client.prompt("Choose a number in the interval [0, 10]")
print(response)
print(f"FIM PROMPT 1:           {datetime.now().strftime("%H:%M:%S")}")

response = llm_client.prompt("in the interval [0, 12], choose a number")
print(f"FIM PROMPT 2:           {datetime.now().strftime("%H:%M:%S")}")
print(response)