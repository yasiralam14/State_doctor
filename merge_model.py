from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

import os

# Define your model paths
base_model_id = "unsloth/Meta-Llama-3.1-8B-Instruct" 
base_adapter_dir = os.path.join(os.path.dirname(__file__), "meta3.18b-state-tracker-grpo-final")

# Automatically find the latest checkpoint
import glob
checkpoint_dirs = glob.glob(os.path.join(base_adapter_dir, "checkpoint-*"))
if checkpoint_dirs:
    # Sort by checkpoint number to get the latest
    adapter_dir = max(checkpoint_dirs, key=lambda x: int(x.split("-")[-1]))
    print(f"Found multiple checkpoints, using the latest: {adapter_dir}")
else:
    adapter_dir = base_adapter_dir

output_dir = os.path.join(os.path.dirname(__file__), "meta3.18b-state-tracker-merged-grpo-final")  # This creates a new directory

tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

# 2. Load the 16-bit base model
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

# 3. CRITICAL: Resize the base model's embeddings to accommodate your new special tokens
base_model.resize_token_embeddings(len(tokenizer))
# Load the SFT adapter into the base model
model = PeftModel.from_pretrained(base_model, adapter_dir)

# Merge the weights and unload the adapter
merged_model = model.merge_and_unload()

# Save the fully merged model and tokenizer to the new directory
merged_model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"Successfully saved merged model to {output_dir}")