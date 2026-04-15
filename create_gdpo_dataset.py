import json
import random

def create_rl_dataset(input_dataset):
    rl_dataset = []
    
    system_prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are an expert clinical diagnostic AI conducting a multi-turn patient interview. "
        "Your objective is to efficiently collect clinical evidence to formulate an accurate "
        "differential diagnosis and identify the ground-truth pathology. You will receive the "
        "patient's latest input alongside the previous turn's state dictionary.\n\n"
        "CORE DIRECTIVES:\n"
        "1. State Updating: You must consume the previous state dictionary and parse the patient's "
        "latest input. You MUST output an updated state dictionary in the exact  JSON format strictly "
        "as Recieved in The prompt BEFORE generating any conversational response.\n"
        "2. Evidence Tracking: Categorize extracted evidence strictly as \"Symptoms\" (active clinical complaints) "
        "or \"Antecedents\" (patient demographics, medical history, or risk factors). Explicitly mark evidence "
        "as positive (present) or negative (absent/denied).\n"
        "3. Inquiry Constraint: Ask exactly ONE targeted question per turn. Prioritize questions that maximize "
        "information gain to narrow your differential diagnosis.\n"
        "4. Termination: Minimize the conversation length. Once diagnostic confidence is achieved, stop asking "
        "questions and output 'DIAGNOSIS: <disease_name>' and stop.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
    )

    for patient in input_dataset:
        turns = patient.get("turns", [])
        num_turns = len(turns)
        if num_turns == 0:
            continue

        target_diagnosis = patient["target_pathology"]

        # Calculate index boundaries for the three information levels
        low_end = max(0, int(0.30 * num_turns) - 1)
        mid_start = low_end + 1
        mid_end = max(mid_start, int(0.75 * num_turns) - 1)
        high_start = mid_end + 1
        high_end = num_turns - 1

        # Safely select one random turn index per bucket
        indices = {
            "lowinfo": random.randint(0, low_end) if low_end >= 0 else 0,
            "midinfo": random.randint(mid_start, mid_end) if mid_end >= mid_start else min(mid_start, high_end),
            "highinfo": random.randint(high_start, high_end) if high_end >= high_start else high_end
        }

        # Deduplicate indices if the conversation is too short to have 3 distinct points
        unique_indices = {k: v for k, v in indices.items()}

        for level, idx in unique_indices.items():
            turn = turns[idx]
            
            # Fetch the previous doctor text, handle the first turn scenario
            prev_doc_text = turns[idx - 1]["output_doctor_text"] if idx > 0 else "None"
            
            patient_msg = turn["input_patient_message"]
            
            # Ensure the previous state is handled as a string
            prev_state = turn["input_previous_state"]
            
            # Extract previous differential length for narrowing reward
            prev_state_dict = prev_state if isinstance(prev_state, dict) else {}
            if isinstance(prev_state, str):
                try:
                    prev_state_dict = json.loads(prev_state)
                except:
                    pass
            prev_diff_length = len(prev_state_dict.get("differential_diagnoses", []))
            
            if isinstance(prev_state, dict):
                prev_state = json.dumps(prev_state, indent=2)

            # Construct the final prompt exactly as requested
            prompt = (
                f"{system_prompt}"
                f"<|prev_agent_start|>{prev_doc_text}<|prev_agent_end|>"
                f"<|user_start|>{patient_msg}<|user_end|>"
                f"<|state_start|>{prev_state}<|state_end|>"
                f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )

            # Append to the final dataset
            rl_dataset.append({
                "prompt": prompt,
                "target_diagnosis": target_diagnosis,
                "information_level": level,
                "prev_diff_length": prev_diff_length
            })

    return rl_dataset

with open('modified_multi_turn_dataset.json', 'r') as f:
    data = json.load(f)
final_data = create_rl_dataset(data)
with open('rl_dataset.json', 'w') as f:
    json.dump(final_data, f, indent=4)