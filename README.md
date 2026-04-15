# 🏥 State-Tracking Doctor LLM

> A fine-tuned medical diagnostic AI powered by **Meta-Llama-3.1-8B** that conducts structured, multi-turn patient interviews and maintains a dynamic internal state to reach accurate diagnoses — trained end-to-end with SFT + GRPO reinforcement learning.

<p align="center">
  <img src="https://img.shields.io/badge/Base%20Model-Llama%203.1%208B-blue?logo=meta" />
  <img src="https://img.shields.io/badge/Training-SFT%20%2B%20GRPO-green" />
  <img src="https://img.shields.io/badge/Dataset-DDXPlus-orange" />
  <img src="https://img.shields.io/badge/Framework-HuggingFace%20%7C%20TRL%20%7C%20PEFT-yellow" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" />
</p>

---

## 🧠 Overview

Standard LLMs asked to act as doctors tend to hallucinate diagnoses or ask poor, repetitive questions. This project takes a **state-tracking** approach: the model maintains a structured JSON state at every conversation turn that tracks symptoms, differential diagnoses, and clinical reasoning — forcing it to behave more like a real physician conducting a systematic interview.

### The Core Idea

```
Patient message → Doctor updates JSON state + asks next question → repeat → final diagnosis
```

Every response from the model consists of two parts:
1. **A structured JSON state update** — tracking symptoms, differential diagnoses, clinical reasoning, and next actions
2. **A natural language response** — the spoken text from the doctor to the patient

This grounded state forces the model to reason systematically and explicitly track its diagnostic hypotheses across turns.

---

## 🏗️ Architecture & Training Pipeline

```
Phase 1: Dataset Generation (Qwen2.5-32B-AWQ)
    ↓ DDXPlus patient CSV → Multi-turn conversations
    ↓ Structured JSON guided decoding (vLLM)
    ↓ Only correct trajectories saved → multi_turn_dataset.jsonl

Phase 2: Supervised Fine-Tuning (SFT)
    ↓ Meta-Llama-3.1-8B-Instruct + QLoRA (r=256)
    ↓ Custom special tokens: <|state_start|>, <|state_end|>, <|agent_start|>, <|agent_end|>
    ↓ ~5,350 training examples | 3 epochs

Phase 3: GRPO Reinforcement Learning
    ↓ Multi-objective reward shaping (6 reward functions)
    ↓ Learns to ask questions adaptively based on info level
    ↓ Final model: meta3.18b-state-tracker-grpo-final
```

---

## 📊 State Schema

The model maintains and updates the following JSON state at every conversation turn:

```json
{
  "patient_profile": "45-year-old male",
  "chief_complaint": "Chest pain radiating to the left arm",
  "positive_findings": ["chest pain", "diaphoresis", "shortness of breath"],
  "negative_findings": ["no fever", "no cough", "no nausea"],
  "differential_diagnoses": [
    "Acute Myocardial Infarction",
    "Unstable Angina",
    "Pulmonary Embolism"
  ],
  "clinical_reasoning": "Chest pain + radiation + diaphoresis strongly suggest ACS. Ruling out PE given no recent immobilization.",
  "memory_verification": "Patient confirmed crushing chest pain radiating to left arm.",
  "next_step_objective": "Ask about cardiac history and recent stress.",
  "action_type": "question"
}
```

When `action_type` switches to `"diagnosis"`, the model commits to its top differential diagnosis.

---

## 🎯 GRPO Reward Functions

The model is trained with **6 composite reward signals** via Group Relative Policy Optimization:

| Reward Function | Description |
|---|---|
| `json_format_reward` | +1.0 for valid JSON with required keys, -1.0 for malformed output |
| `action_type_reward` | Rewards/penalizes question vs diagnosis based on info level (low/mid/high) |
| `differential_presence_reward` | Rewards keeping the true diagnosis in the differential list |
| `differential_top_reward` | +2.0 for ranking the true diagnosis first; +5.0 for correct final diagnosis |
| `differential_narrowing_reward` | Rewards actively pruning the differential each turn |
| `diagnosis_format_reward` | +2.0 for exact `"Diagnosis: {condition}"` format compliance |

---

## 🗂️ Repository Structure

```
state_doctor/
├── 📄 README.md
│
├── 🧬 Dataset Generation
│   ├── generate_conversations.py     # Synthetic multi-turn dataset from DDXPlus (Qwen-32B guided)
│   ├── analyze_data.py               # Dataset inspection and statistics
│   ├── clean_multi_turn.py           # Data cleaning utilities
│   ├── correct_first_turn.py         # Fix first-turn formatting issues
│   ├── correct_missing_symptoms.py   # Patch missing symptom fields
│   ├── remove_diff_diagnosis.py      # Filter invalid trajectories
│   ├── update_diagnoses.py           # Standardize final diagnosis formatting
│   ├── prepend_system_prompt.py      # Add system prompts to dataset
│   └── convert_jsnonl.py             # JSON ↔ JSONL conversion
│
├── 🏋️ Training
│   ├── train_sft_doctor.py           # Phase 2: SFT with QLoRA (r=256)
│   ├── train_sft.py                  # Alternative SFT trainer
│   ├── sloth_sft_trainer.py          # Unsloth-accelerated SFT variant
│   ├── train_gdpo.py                 # Phase 3: GRPO with 6 reward functions
│   └── merge_model.py                # Merge LoRA adapter → full model
│
├── 📏 Evaluation
│   ├── evaluate_sft_doctor.py        # Full evaluation pipeline (base vs SFT)
│   ├── create_gdpo_dataset.py        # Build GRPO training dataset
│   ├── create_sft_pairs.py           # Build (x, y) SFT pairs
│   └── investigate_prompt.py         # Debug and inspect model outputs
│
├── 📦 Data Files (raw DDXPlus)
│   ├── release_train_patients.csv    # Training patients (~670MB)
│   ├── release_test_patients.csv     # Test patients
│   ├── release_validate_patients.csv # Validation patients
│   ├── release_conditions.json       # Disease condition metadata
│   └── release_evidences.json        # Symptom/evidence metadata
│
├── 📜 Generated Datasets
│   ├── multi_turn_dataset.jsonl      # Raw generated conversations
│   ├── formatted_processed_data.json # SFT-formatted (x, y) pairs
│   └── rl_dataset.json               # GRPO training dataset
│
├── 🧪 Evaluation Logs
│   ├── base_evaluation_logs.json     # Base model (Llama-3.1-8B) results
│   ├── sft_evaluation_logs.json      # SFT model results
│   ├── sft_evaluation_results.json   # Summary metrics
│   └── logs/sft_train_log.log        # Training loss curves
│
└── 🤖 Model Artifacts
    └── meta3.18b-state-tracker-finetuned/  # SFT LoRA adapter (not included – see below)
        ├── adapter_config.json
        ├── adapter_model.safetensors        # ~14.3 GB — download from release
        ├── tokenizer.json
        └── tokenizer_config.json
```

---

## ⚙️ Setup & Installation

### Requirements

```bash
pip install torch transformers peft trl datasets vllm wandb pandas
```

Tested with:
- Python 3.10
- CUDA 12.x
- ~24GB VRAM (A100/H100 recommended for training; RTX 3090/4090 for inference)

### Clone the Repository

```bash
git clone https://github.com/your-username/state-doctor-llm.git
cd state-doctor-llm
```

---

## 🚀 Usage

### 1. Generate Training Data from DDXPlus

```bash
# Requires DDXPlus CSV files in the project directory
python generate_conversations.py
```

Uses `Qwen2.5-32B-Instruct-AWQ` via vLLM with structured JSON output to generate 1,000+ high-quality multi-turn diagnostic conversations. Only trajectories where the model correctly diagnoses the patient are saved.

### 2. Prepare the SFT Dataset

```bash
python create_sft_pairs.py
python prepend_system_prompt.py
```

### 3. Train the SFT Model

```bash
python train_sft_doctor.py
```

Key hyperparameters:
- Base: `unsloth/Meta-Llama-3.1-8B-Instruct`
- LoRA rank: `r=256`, `lora_alpha=512`
- New special tokens: `<|state_start|>`, `<|state_end|>`, `<|agent_start|>`, `<|agent_end|>`
- 3 epochs, LR: `2e-5`, 4-bit QNF quantization

### 4. Merge the Adapter

```bash
python merge_model.py
```

### 5. Train with GRPO

```bash
python train_gdpo.py
```

### 6. Evaluate

```bash
python evaluate_sft_doctor.py
```

Runs both the base model and the fine-tuned model through multi-turn patient simulations and uses an LLM judge to evaluate diagnostic accuracy.

---

## 📈 Training Results

**SFT Training Loss** (3 epochs, 5,350 examples):

| Step | Loss | Epoch |
|------|------|-------|
| 10 | 0.5624 | 0.02 |
| 50 | 0.1772 | 0.43 |
| 100 | 0.1493 | 0.74 |
| 636 (epoch 1) | eval_loss: **0.1335** | 1.0 |
| 1272 (epoch 2) | eval_loss: **~0.085** | 2.0 |

The model converges quickly and shows consistent improvement in state-formatting accuracy.

---

## 🤖 Model Download

> ⚠️ The fine-tuned LoRA adapter (`adapter_model.safetensors`) is **~14.3 GB** and cannot be hosted directly on GitHub.

**Download from:** *(coming soon — Hugging Face Hub or GitHub Release)*

To load locally once downloaded:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model_id = "unsloth/Meta-Llama-3.1-8B-Instruct"
adapter_path   = "./meta3.18b-state-tracker-finetuned"

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
base_model.resize_token_embeddings(len(tokenizer))
model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload()
```

---

## 📋 Dataset

This project uses the **[DDXPlus](https://github.com/mila-iqia/ddxplus)** dataset — a large-scale multi-label medical diagnosis dataset with:
- **~1.3M synthetic patient cases**
- **49 disease conditions** with associated symptoms and evidence codes
- Train / Validate / Test splits

The raw DDXPlus CSV files are **not included** in this repo due to size (670MB+ for the training split). Download them from the [official DDXPlus repository](https://github.com/mila-iqia/ddxplus).

---

## 🔬 Key Design Choices

### Why State Tracking?
Standard conversational models tend to forget earlier symptoms and loop with repetitive questions. By externalizing the state as a structured JSON object in every turn, the model is forced to explicitly:
- Track what it has already confirmed/denied
- Reason about which diagnoses remain viable
- Decide when it has enough evidence to commit to a diagnosis

### Why QLoRA r=256?
We use a high rank to maximize expressive capacity — the model needs to learn fundamentally new output formats (structured JSON + special token delimiters) while retaining general medical knowledge from pre-training. Standard `r=8` or `r=16` adapters were found to be insufficient.

### Why GRPO over PPO?
GRPO (Group Relative Policy Optimization) is simpler to implement, requires no separate critic/reward model, and works well with multiple reward signals. It excels at structured output tasks where the reward is rule-based and deterministic.

---

## 📝 Citation

If you use this work, please cite:

```bibtex
@misc{statedoctor2026,
  title   = {State-Tracking Doctor LLM: Multi-Turn Medical Diagnostics with Structured Reasoning},
  author  = {Yasir Alam},
  year    = {2026},
  url     = {https://github.com/your-username/state-doctor-llm}
}
```

---

## 📜 License

This project is released under the [MIT License](LICENSE).

The underlying model weights are subject to [Meta's Llama 3.1 Community License](https://llama.meta.com/llama-downloads/).

The DDXPlus dataset is subject to its own [license terms](https://github.com/mila-iqia/ddxplus).

---

<p align="center">
  Built with ❤️ using HuggingFace Transformers, PEFT, TRL, and vLLM
</p>
