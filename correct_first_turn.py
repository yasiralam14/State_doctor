import json
import torch
from transformers import pipeline

# 1. Load the dataset
input_file = "multi_turn_dataset.json"
output_file = "corrected_multi_turn_dataset.json"

with open(input_file, "r") as f:
    data = json.load(f)

# 2. Initialize a small LLM pipeline 
# Qwen2.5-0.5B is extremely lightweight and fast for this type of rephrasing
pipe = pipeline(
    "text-generation", 
    model="Qwen/Qwen2.5-0.5B-Instruct", 
    device="cuda" if torch.cuda.is_available() else "cpu"
)

def rephrase_symptom(original_text):
    messages = [
        {
            "role": "system", 
            "content": "You are a patient. Rewrite the prompt into a direct, first-person statement about your symptoms. Do not ask questions. Do not use placeholders."
        },
        {
            "role": "user", 
            "content": "Doctor, I am coming in because: Do you have a fever (either felt or measured with a thermometer)?"
        },
        {
            "role": "assistant", 
            "content": "Doctor, I've been running a fever."
        },
        {
            "role": "user", 
            "content": "Doctor, I am coming in because: Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for?"
        },
        {
            "role": "assistant", 
            "content": "Doctor, I have some lesions and redness on my skin."
        },
        {
            "role": "user", 
            "content": original_text
        }
    ]
    
    prompt = pipe.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    outputs = pipe(prompt, max_new_tokens=40, do_sample=False)
    
    # Extract just the model's generated response
    response = outputs[0]["generated_text"][len(prompt):].strip()
    
    # Clean up any quotes the model might add
    return response.strip("\"'")

# 3. Iterate through patients and modify the first turn
for patient in data:
    # Check if 'turns' exists and has at least one turn
    if "turns" in patient and len(patient["turns"]) > 0:
        first_turn = patient["turns"][0]
        original_msg = first_turn["input_patient_message"]
        
        # Pass the message to the LLM
        new_msg = rephrase_symptom(original_msg)
        
        # Update the JSON structure
        first_turn["input_patient_message"] = new_msg
        
        print(f"Original: {original_msg}")
        print(f"Updated:  {new_msg}\n")

# 4. Save the modified data back to a JSON file
with open(output_file, "w") as f:
    json.dump(data, f, indent=4)

print(f"Done. Saved to {output_file}")