import json
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from datasets import load_dataset
import torch

# 1. State Parsing & Format Reward
def json_format_reward(completions, **kwargs):
    """Reward +1.0 for valid JSON matching the state blueprint, -1.0 for invalid."""
    rewards = []
    for completion in completions:
        try:
            state_text = completion.split("<|state_start|>")[1].split("<|state_end|>")[0]
            parsed = json.loads(state_text)
            
            if "differential_diagnoses" in parsed and "action_type" in parsed:
                if parsed["action_type"] in ["question", "diagnosis"]:
                    rewards.append(1.0)
                else:
                    rewards.append(-0.5)
            else:
                rewards.append(-0.5) 
        except Exception:
            rewards.append(-1.0) 
    return rewards

# 2. Action Type Logic (Low/Mid/High)
def action_type_reward(completions, information_level, **kwargs):
    """Rewards or penalizes the action sequence based on info level."""
    rewards = []
    for comp, level in zip(completions, information_level):
        try:
            state_text = comp.split("<|state_start|>")[1].split("<|state_end|>")[0]
            parsed = json.loads(state_text)
            action = parsed.get("action_type")
            reward = 0.0
            
            # Universal penalty to discourage infinite questioning back-and-forth
            if action == "question":
                reward -= 0.1
                
            if level == "lowinfo":
                if action == "diagnosis": reward -= 2.0
                elif action == "question": reward += 1.0
            elif level == "highinfo":
                if action == "question": reward -= 2.0
                
            rewards.append(reward)
        except Exception:
            rewards.append(0.0)
    return rewards

# 3. Differential Presence Reward (Is correct diagnosis in the list?)
def differential_presence_reward(completions, target_diagnosis, information_level, **kwargs):
    """Rewards having the target diagnosis anywhere in the differential."""
    rewards = []
    for comp, target, level in zip(completions, target_diagnosis, information_level):
        try:
            state_text = comp.split("<|state_start|>")[1].split("<|state_end|>")[0]
            parsed = json.loads(state_text)
            diff_diag_lower = [d.lower().strip() for d in parsed.get("differential_diagnoses", [])]
            target_lower = target.lower().strip()
            
            is_in_list = any(target_lower in d for d in diff_diag_lower)
            reward = 0.0
            
            if is_in_list:
                reward += 1.0
            else:
                if level in ["midinfo", "highinfo"]:
                    reward -= 1.5 
                else:
                    reward -= 0.5
                    
            if len(diff_diag_lower) > 10:
                reward -= 0.5 
                
            rewards.append(reward)
        except Exception:
            rewards.append(0.0)
    return rewards

# 4. Differential Top / Diagnosis Reward (Is it the primary focus?)
def differential_top_reward(completions, target_diagnosis, information_level, **kwargs):
    """Rewards placing target at the top, and handles diagnosis correctness scaling."""
    rewards = []
    for comp, target, level in zip(completions, target_diagnosis, information_level):
        try:
            state_text = comp.split("<|state_start|>")[1].split("<|state_end|>")[0]
            parsed = json.loads(state_text)
            action = parsed.get("action_type")
            diff_diag_lower = [d.lower().strip() for d in parsed.get("differential_diagnoses", [])]
            target_lower = target.lower().strip()
            
            is_top = len(diff_diag_lower) > 0 and (target_lower in diff_diag_lower[0] or diff_diag_lower[0] in target_lower)
            reward = 0.0
            
            # Universal +2 for being at the top
            if is_top:
                reward += 2.0
                
            # If formulating a final diagnosis, did you guess right?
            if action == "diagnosis":
                if is_top:
                    if level == "highinfo": reward += 5.0
                    elif level == "midinfo": reward += 3.0 # Rewarding correct early diagnosis!
                    elif level == "lowinfo": reward += 1.0 # Lucky early guess
                else:
                    # Penalize wrong diagnosis heavily
                    if level == "highinfo": reward -= 3.0
                    elif level == "midinfo": reward -= 2.0
            rewards.append(reward)
        except Exception:
            rewards.append(0.0)
    return rewards

# 5. Differential Narrowing Reward (Filtering out uncertain items)
def differential_narrowing_reward(completions, prev_diff_length, **kwargs):
    """Rewards models that prune their differential diagnosis list from prior state."""
    rewards = []
    for comp, prev_len in zip(completions, prev_diff_length):
        try:
            state_text = comp.split("<|state_start|>")[1].split("<|state_end|>")[0]
            parsed = json.loads(state_text)
            curr_len = len(parsed.get("differential_diagnoses", []))
            
            reward = 0.0
            
            # Don't wipe to zero
            if curr_len == 0:
                reward -= 2.0 
            # If there was a list before, did we narrow it?
            elif prev_len > 0:
                if curr_len < prev_len:
                    reward += 1.0 # Great job pruning
                elif curr_len > prev_len:
                    reward -= 0.5 # Added more, mild penalty
                    
            rewards.append(reward)
        except Exception:
            rewards.append(0.0)
    return rewards

# 6. Diagnosis Format Reward
def diagnosis_format_reward(completions, **kwargs):
    """Rewards strict adherence to 'Diagnosis: {predicted diagnosis}' format when action_type is diagnosis."""
    rewards = []
    for comp in completions:
        try:
            state_text = comp.split("<|state_start|>")[1].split("<|state_end|>")[0]
            parsed = json.loads(state_text)
            action = parsed.get("action_type")
            
            reward = 0.0
            
            if action == "diagnosis":
                diff_diag = parsed.get("differential_diagnoses", [])
                
                # Extract the natural text response
                doctor_text = comp.split("<|state_end|>")[-1].strip()
                doctor_text = doctor_text.replace("<|agent_start|>", "").replace("<|agent_end|>", "").strip()
                
                if len(diff_diag) > 0:
                    predicted_diagnosis = diff_diag[0].strip()
                    expected_text = f"Diagnosis: {predicted_diagnosis}"
                    
                    if doctor_text.lower() == expected_text.lower():
                        reward += 2.0  # Full reward for exact format match
                    elif doctor_text.lower().startswith("diagnosis:"):
                        reward += 0.5  # Partial reward for at least using the prefix
                    else:
                        reward -= 2.0  # Heavy penalty for ignoring the exact text format instruction
                else:
                    reward -= 1.0  # Penalty: making a diagnosis without any differential diagnoses list
                    
            rewards.append(reward)
        except Exception:
            rewards.append(0.0)
    return rewards

# ==========================================
# Training Setup
# ==========================================

if __name__ == "__main__":
    model_name = "/home/salam4/state_llms/state_doctor/meta3.18b-state-tracker-merged"
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,

    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        device_map={"": "cuda:0"},  
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        use_cache=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    dataset = load_dataset("json", data_files="rl_dataset.json", split="train")

    training_args = GRPOConfig(
        output_dir="meta3.18b-state-tracker-grpo",
        learning_rate=1e-6,
        num_train_epochs=1,
        per_device_train_batch_size=1, 
        gradient_accumulation_steps=4,
        num_generations=4,
        max_completion_length=512,
        multi_objective_aggregation="normalize_then_sum",
        beta=0.05,
        use_vllm=False,
        gradient_checkpointing=True,
    
    )

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
        reward_funcs=[
            json_format_reward, 
            action_type_reward,
            differential_presence_reward,
            differential_top_reward,
            differential_narrowing_reward,
            diagnosis_format_reward
        ],
    )

    trainer.train()
    
    trainer.model.save_pretrained("meta3.18b-state-tracker-grpo-final")
    tokenizer.save_pretrained("meta3.18b-state-tracker-grpo-final")