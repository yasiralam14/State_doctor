import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. Load the tokenizer and model
model_id = "unsloth/Meta-Llama-3.1-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

# Setup variables (using placeholders to make the script runnable)
PATIENT_SYSTEM_PROMPT = "You are a patient. Your symptoms are: {symptoms}"
true_symptoms = "headache and slight nausea"
doctor_query = "When did these symptoms start?"

messages = [
    {"role": "system", "content": PATIENT_SYSTEM_PROMPT.format(symptoms=true_symptoms)},
    {"role": "user", "content": f"Doctor: {doctor_query}"}
]

# 2. Apply the chat template to get the exact raw string
prompt = tokenizer.apply_chat_template(
    messages, 
    tokenize=False, 
    add_generation_prompt=True
)

# === WHAT IS FED TO THE MODEL ===
print("=== EXACT INPUT FED TO MODEL ===")
print(prompt)
print("================================\n")

# 3. Tokenize the string and generate a response
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=150,
    temperature=0.6,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

# 4. Slice the output to get only the new tokens, then decode
input_length = inputs['input_ids'].shape[1]
generated_tokens = outputs[0][input_length:]
response_text = tokenizer.decode(generated_tokens, skip_special_tokens=False)

# === WHAT THE MODEL RETURNS ===
print("=== EXACT OUTPUT RETURNED BY MODEL ===")
print(response_text)
print("======================================")