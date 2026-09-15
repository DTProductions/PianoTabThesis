from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

messages = [
    {"role": "user", "content": "Hello, how are you?"}
]

# --------------------------------------------------
# Method 1: Qwen model-card approach
# --------------------------------------------------

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

tokens_qwen = tokenizer(
    text,
    return_tensors="pt",
)

# --------------------------------------------------
# Method 2: Explicitly disable special tokens
# --------------------------------------------------

tokens_no_special = tokenizer(
    text,
    add_special_tokens=False,
    return_tensors="pt",
)

# --------------------------------------------------
# Method 3: Hugging Face recommended approach
# --------------------------------------------------

tokens_direct = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
)

# --------------------------------------------------
# Compare
# --------------------------------------------------

qwen_ids = tokens_qwen["input_ids"][0]
no_special_ids = tokens_no_special["input_ids"][0]
direct_ids = tokens_direct["input_ids"][0]

print("Rendered template:")
print(repr(text))
print()

print("Qwen two-step token count:       ", len(qwen_ids))
print("Two-step + add_special_tokens=False:", len(no_special_ids))
print("Direct tokenize=True token count:", len(direct_ids))
print()

print("Qwen == no_special:",
      qwen_ids.tolist() == no_special_ids.tolist())

print("Qwen == direct:",
      qwen_ids.tolist() == direct_ids.tolist())

print("no_special == direct:",
      no_special_ids.tolist() == direct_ids.tolist())

# --------------------------------------------------
# Show tokens
# --------------------------------------------------

print("\nQwen two-step:")
print(tokenizer.convert_ids_to_tokens(qwen_ids))

print("\nTwo-step + add_special_tokens=False:")
print(tokenizer.convert_ids_to_tokens(no_special_ids))

print("\nDirect tokenize=True:")
print(tokenizer.convert_ids_to_tokens(direct_ids))