from unsloth import FastLanguageModel
import torch
from datasets import load_dataset, Dataset  # Added Dataset import
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM
import json  # Added json import
import wandb # Added wandb import

max_seq_length = 2048

# Initialize WandB (Remove the hardcoded key for security)
wandb.login(key="0ce56922c7ea30310a87d49246b15bc7d7ca9c89")
wandb.init(project="state-tracking-llm", name="llama-3.1-8b-sft-qlora")

data_path = "./formatted_processed_dataset.json"
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

dataset = Dataset.from_list(data)

custom_special_tokens = [
    "<|user_start|>", "<|user_end|>", 
    "<|state_start|>", "<|state_end|>", 
    "<|agent_start|>", "<|agent_end|>"
]

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    load_in_4bit = True,
    load_in_16bit = False,
    full_finetuning = False,
)

# 1. Add special tokens
tokenizer.add_special_tokens({
    "pad_token": "<|pad|>", 
    "additional_special_tokens": custom_special_tokens
})

# 2. Resize embeddings BEFORE creating the PEFT model
model.resize_token_embeddings(len(tokenizer))

# 3. Create PEFT model
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    modules_to_save = ["embed_tokens", "lm_head"], # Required to train the new custom tokens
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    max_seq_length = max_seq_length,
)

def combine_x_y(example):
    return {"text": example["x"] + example["y"]}

dataset = dataset.map(combine_x_y)

response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    tokenizer = tokenizer,
    dataset_text_field = "text",
    data_collator = collator,
    args = SFTConfig(
        max_seq_length = max_seq_length,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        warmup_steps = 10,
        num_train_epochs = 3,
        logging_steps = 1,
        output_dir = "outputs_medical_agent",
        optim = "adamw_8bit",
        seed = 3407,
        dataset_num_proc = 1,
    ),
)

trainer.train()
model.save_pretrained("medical_lora_model")
tokenizer.save_pretrained("medical_lora_model")