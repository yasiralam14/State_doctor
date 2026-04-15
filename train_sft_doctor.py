import json
import torch
import wandb
import os
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    prepare_model_for_kbit_training
)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

wandb.login(key="0ce56922c7ea30310a87d49246b15bc7d7ca9c89")

# 1. Configuration
model_id = "unsloth/Meta-Llama-3.1-8B-Instruct"
output_dir = "./meta3.18b-state-tracker-finetuned"
data_path = "./formatted_processed_data.json"

custom_special_tokens = [
    "<|user_start|>", "<|user_end|>", 
    "<|state_start|>", "<|state_end|>", 
    "<|agent_start|>", "<|agent_end|>",
    "<|prev_agent_start|>", "<|prev_agent_end|>"
]

# 2. Initialize WandB
wandb.init(project="state-tracking-llm", name="qwen3-8b-sft-qlora")

# 3. Load Dataset and Split
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

dataset = Dataset.from_list(data)
split_dataset = dataset.train_test_split(test_size=0.05, seed=42)
train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]

# 4. Load Tokenizer & Add Special Tokens
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.add_special_tokens({
    "pad_token": "<|pad|>", 
    "additional_special_tokens": custom_special_tokens
})

# 5. Load Model in 4-bit & Resize Embeddings
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)
model.resize_token_embeddings(len(tokenizer))

# 6. Apply QLoRA
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=256, 
    lora_alpha=512, 
    target_modules="all-linear",
    modules_to_save=["embed_tokens", "lm_head"], # Crucial for new tokens
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters() 

# 7. Preprocessing and Masking Logic
def preprocess_function(example):
    x_tokens = tokenizer(example["x"], add_special_tokens=False)["input_ids"]
    y_tokens = tokenizer(example["y"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    
    input_ids = x_tokens + y_tokens
    labels = [-100] * len(x_tokens) + y_tokens
    attention_mask = [1] * len(input_ids)
    
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask
    }

print("Tokenizing and masking datasets...")
train_dataset = train_dataset.map(preprocess_function, remove_columns=["x", "y"])
eval_dataset = eval_dataset.map(preprocess_function, remove_columns=["x", "y"])

# 8. Training Arguments
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    learning_rate=2e-5,
    num_train_epochs=3,
    bf16=True, 
    gradient_checkpointing=True, 
    report_to="wandb",
    logging_dir="./logs",
    optim="adamw_bnb_8bit",
)

# 9. Trainer Initialization
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
)

# 10. Train and Save
print("Starting training...")
trainer.train()

print("Saving final model...")
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
wandb.finish()