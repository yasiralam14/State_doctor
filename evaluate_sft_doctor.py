import json
import pandas as pd
import re
import gc
import torch
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel

# --- Configuration ---
NUM_PATIENTS = 1  
BATCH_SIZE = 25     
MAX_TURNS = 35 
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"  
SFT_MODEL_PATH = "/home/salam4/state_llms/state_doctor/meta3.18b-state-tracker-merged-grpo"
BASE_OUTPUT_FILE = "base_evaluation_logs.json"
SFT_OUTPUT_FILE = "sft_evaluation_logs.json"

# --- Load Dataset ---
print("Loading DDXPlus dataset...")
df_test = pd.read_csv("release_test_patients.csv").head(NUM_PATIENTS)
with open("release_conditions.json", "r") as f:
    conditions = json.load(f)
with open("release_evidences.json", "r") as f:
    evidences_meta = json.load(f)

def decode_evidences(evidence_list_str):
    import ast
    codes = ast.literal_eval(evidence_list_str)
    readable = []
    for code in codes:
        if "_@_" in code:
            base_code, value = code.split("_@_")
            question = evidences_meta.get(base_code, {}).get("question_en", base_code)
            value_text = evidences_meta.get(base_code, {}).get("value_meaning", {}).get(value, {}).get("en", value)
            readable.append(f"- {question} -> {value_text}")
        else:
            readable.append(f"- {evidences_meta.get(code, {}).get('question_en', code)}")
    return "\n".join(readable)

# --- Prompts ---
JUDGE_SYSTEM_PROMPT = (
    "You are an expert medical evaluator. You are given the ground truth diagnosis for a patient and the text of a doctor's final diagnostic response. "
    "Your task is to determine if the doctor's diagnosis matches the ground truth. "
    "Respond with exactly 'YES' if it is medically correct (or a highly related valid synonym), and 'NO' if it is incorrect or misses the main diagnosis. Provide no other text."
)

SYSTEM_PROMPT = (
    "You are a medical doctor. Ask the patient one question at a time to determine their diagnosis. "
    "When you are confident, output exactly 'DIAGNOSIS: <disease_name>' and stop."
)

PATIENT_SYSTEM_PROMPT = (
    "You are a patient playing a role. Your ONLY true symptoms and positive medical history are listed here:\n{symptoms}\n\n"
    "RULES:\n"
    "1. If the doctor asks about a symptom that IS in your list, answer 'yes' and provide any specific details listed.\n"
    "2. If the doctor asks about a symptom that IS NOT in your list, you MUST explicitly say 'no' or deny it.\n"
    "3. If the doctor asks about MULTIPLE symptoms in one question, explicitly answer for EACH one (e.g., 'Yes I have a fever, but no I do not have a cough').\n"
    "4. Do not volunteer extra information they did not ask for. Keep it brief."
)

SFT_SYSTEM_PROMPT = (
   """You are an expert diagnostic AI. 

You will receive the previous agent response, the user query, and the previous state dictionary. 
Your task is to update the state dictionary based on the latest input. You must output the updated state first, followed immediately by your natural text response to the patient.

RULES FOR STATE UPDATING:
1. POLARITY CATEGORIZATION (STRICT): 
   - 'positive_findings': Symptoms currently experienced, confirmed medical history.
   - 'negative_findings': Symptoms explicitly denied, denied medical history.
   - CRITICAL: Never put a negated symptom in the positive array. If the patient says they do not have a cough, put "cough" in negative_findings, NOT "no cough" in positive_findings.
2. REASONING CONSTRAINTS (ANTI-REGURGITATION): 
   - memory_verification: Maximum ONE sentence. State only the status of the single symptom the patient JUST answered.
   - clinical_reasoning: Maximum THREE sentences. Explain how the newest finding updates your clinical suspicion. 
   - next_step_objective: Maximum ONE sentence. If gathering evidence, state the next symptom to investigate. If confident in the diagnosis, state "Provide final diagnosis."
3. DIAGNOSIS PROTOCOL (CRITICAL):
   - Set "action_type" to "question" while gathering evidence.
   - Set "action_type" to "diagnosis" AS SOON AS the gathered evidence gives you high clinical confidence in a single primary condition. You must state this final diagnosis in the spoken_text.
4. OUTPUT: Strictly adhere to the requested JSON schema.
5. DIFFERENTIAL DIAGNOSIS TRACKING (CRITICAL):
   - You MUST update the 'differential_diagnoses' array at every turn.
   - HYPOTHESIS EVOLUTION: You may eliminate conditions that are ruled out by negative findings OR add new conditions if current symptoms suggest a pathology not previously considered.
   - BRIDGING LOGIC: If you add a new condition to the array that was not there in the previous turn, your 'clinical_reasoning' MUST explicitly explain why the new evidence (e.g., a specific positive finding) justifies expanding the search to this new diagnosis.
   - REASONING-STATE SYNC: The array must be a strict, filtered reflection of your written 'clinical_reasoning'. Never mention a diagnosis in the text that isn't in the array, and vice versa.
   - DYNAMIC DIFFERENTIAL RE-EVALUATION: > With every new finding (positive or negative), you must perform a zero-base reassessment of your entire differential list. Do not merely carry over the previous state. Immediately purge any diagnosis that is medically contradicted by the latest negative findings or has become statistically unlikely. The list must progressively narrow at each turn to reflect the current evidence.
   - FINAL DIAGNOSIS: Before setting action_type to "diagnosis," the target condition should ideally be the top-ranked item in your 'differential_diagnoses' list."""
)

def parse_sft_output(output_text):
    # 1. Try the standard tag-based extraction first
    state_match = re.search(r'<\|state_start\|>(.*?)<\|state_end\|>', output_text, re.DOTALL)
    agent_match = re.search(r'<\|agent_start\|>(.*?)<\|agent_end\|>', output_text, re.DOTALL)
    
    if state_match:
        new_state = state_match.group(1).strip()
        agent_response = agent_match.group(1).strip() if agent_match else output_text.replace(state_match.group(0), "").replace("<|state_start|>", "").replace("<|state_end|>", "").strip()
        return new_state, agent_response
    
    # 2. Fallback: If tags are missing/stripped but a JSON object is present
    try:
        # Find where the JSON starts
        start_idx = output_text.find('{')
        if start_idx != -1:
            # raw_decode extracts the first valid JSON object and returns the end index
            decoder = json.JSONDecoder()
            state_dict, end_idx = decoder.raw_decode(output_text[start_idx:])
            
            new_state = json.dumps(state_dict)
            # The agent response is whatever text comes after the JSON ends
            agent_response = output_text[start_idx + end_idx:].strip()
            
            # Clean up any leftover hanging tags from the text
            agent_response = re.sub(r'<\|.*?\|>', '', agent_response).strip()
            
            return new_state, agent_response
    except json.JSONDecodeError:
        pass # If JSON is completely malformed, fallback to PARSE_FAILED logic
        
    return None, output_text.strip()

# --- Pre-process Patient Data Profiles ---
patient_data = []
print("Preparing patient profiles...")
for idx, row in df_test.iterrows():
    ground_truth_disease = conditions[row['PATHOLOGY']]['cond-name-eng']
    initial_evidence_code = row['INITIAL_EVIDENCE']
    true_symptoms_text = decode_evidences(row['EVIDENCES'])
    raw_initial_msg = evidences_meta.get(initial_evidence_code, {}).get("question_en", initial_evidence_code)
    
    patient_data.append({
        "idx": idx,
        "truth": ground_truth_disease,
        "raw_initial": raw_initial_msg,
        "true_symptoms": true_symptoms_text,
        "patient_initial_msg": "", 
        "combined_symptoms_text": ""
    })

# --- Core Evaluation Engine ---
def run_evaluation_phase(model_path, is_sft, patient_data):
    print(f"\nInitializing vLLM for {model_path}...")
    llm = LLM(
        model=model_path,
        quantization="bitsandbytes" if not is_sft else None, 
        dtype="bfloat16" if is_sft else "auto",
        max_model_len=4096,
        gpu_memory_utilization=0.8,  # Leaves enough headroom for the sampler
    )
    tokenizer = llm.get_tokenizer()
    terminators = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]
    sampling_params = SamplingParams(temperature=0.1, max_tokens=500, stop_token_ids=terminators,skip_special_tokens=False)
    patient_sampling_params = SamplingParams(temperature=0.0, max_tokens=50, stop_token_ids=terminators)

    # 1. Generate Initial Patient Messages (Only needed during the first phase)
    if not is_sft:
        print("Generating initial patient statements...")
        for i in range(0, len(patient_data), BATCH_SIZE):
            batch = patient_data[i:i+BATCH_SIZE]
            rephrase_prompts = [
                tokenizer.apply_chat_template([
                    {"role": "system", "content": "Convert the doctor's question into a brief, first-person patient statement confirming the symptom. Only output the patient's statement and nothing else. Example: 'Do you have a fever?' -> 'I have a fever.'"},
                    {"role": "user", "content": f"Question: {p['raw_initial']}"}
                ], tokenize=False, add_generation_prompt=True) for p in batch
            ]
            rephrase_outputs = llm.generate(rephrase_prompts, patient_sampling_params, use_tqdm=False)
            for j, out in enumerate(rephrase_outputs):
                patient_data[i+j]["patient_initial_msg"] = out.outputs[0].text.strip()
                patient_data[i+j]["combined_symptoms_text"] = f"Initial complaint: {patient_data[i+j]['patient_initial_msg']} | Other symptoms and antecedents: {patient_data[i+j]['true_symptoms']}"

    # Initialize Log Structure
    patient_logs = []
    for p in patient_data:
        patient_logs.append({
            "patient_id": p["idx"],
            "target_disease": p["truth"],
            "total_turns": 0,
            "model_diagnosis": "None",
            "is_correct": False,
            "turns": []
        })

    print(f"Starting batched evaluation for {'SFT' if is_sft else 'Base'} Model...")
    for batch_start in range(0, NUM_PATIENTS, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, NUM_PATIENTS)
        current_batch_data = patient_data[batch_start:batch_end]
        actual_batch_size = len(current_batch_data)
        
        active_indices = list(range(actual_batch_size))
        current_queries = [p["patient_initial_msg"] for p in current_batch_data]

        for i in active_indices:
            global_i = batch_start + i
            print(f"\n{'='*60}")
            print(f"=== Starting Conversation | Patient {global_i} ===")
            print(f"Patient Initial Statement: {current_queries[i]}")
            print(f"{'='*60}\n")

        if is_sft:
            states = ['{"patient_profile": "", "chief_complaint": "", "confirmed_symptoms": [], "ruled_out_symptoms": [], "medical_history_and_risk_factors": [], "differential_diagnoses": [], "clinical_reasoning": "Initial evaluation", "next_step_objective": "Determine chief complaint", "action_type": "question"}'] * actual_batch_size
            prev_docs = ["None"] * actual_batch_size
        else:
            messages = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p["patient_initial_msg"]}] for p in current_batch_data]

        for turn in range(MAX_TURNS):
            if not active_indices:
                break
                
            print(f"Batch {batch_start}-{batch_end-1} | Turn {turn+1}")
            
            # --- Generate Doctor Prompts ---
            if is_sft:
                doctor_prompts = [tokenizer.apply_chat_template([
                    {"role": "system", "content": SFT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"<|prev_agent_start|>{prev_docs[i]}<|prev_agent_end|><|user_start|>{current_queries[i]}<|user_end|><|state_start|>{states[i]}<|state_end|>"}
                ], tokenize=False, add_generation_prompt=True) for i in active_indices]
            else:
                doctor_prompts = [tokenizer.apply_chat_template(messages[i], tokenize=False, add_generation_prompt=True) for i in active_indices]

            doctor_outputs = llm.generate(doctor_prompts, sampling_params, use_tqdm=True)
            
            next_active = []
            patient_reply_prompts = []
            patient_reply_indices = []

            # --- Parse Output & Log Data ---
            for idx_in_active, out in enumerate(doctor_outputs):
                original_i = active_indices[idx_in_active]
                global_i = batch_start + original_i
                raw_gen = out.outputs[0].text.strip()
                
                turn_log = {
                    "turn_number": turn + 1,
                    "patient_query": current_queries[original_i]
                }

                if is_sft:
                    turn_log["prev_state"] = states[original_i]
                    parsed_state, doc_response = parse_sft_output(raw_gen)
                    turn_log["updated_state"] = parsed_state if parsed_state else "PARSE_FAILED"
                    turn_log["doctor_response"] = doc_response
                    
                    if parsed_state: 
                        states[original_i] = parsed_state
                    prev_docs[original_i] = doc_response

                    print(f"\n---------- DOCTOR TURN {turn+1} | PATIENT {global_i} (SFT) ----------")
                    try:
                        print(f"[State Update]:\n{json.dumps(json.loads(parsed_state), indent=2) if parsed_state else 'PARSE_FAILED'}")
                    except:
                        print(f"[State Update]:\n{parsed_state}")
                    print(f"\n[Spoken Response]:\n{doc_response}")
                    print("-" * 65)
                else:
                    doc_response = raw_gen
                    turn_log["doctor_response"] = doc_response
                    messages[original_i].append({"role": "assistant", "content": doc_response})

                    print(f"\n---------- DOCTOR TURN {turn+1} | PATIENT {global_i} (BASE) ----------")
                    print(f"[Spoken Response]:\n{doc_response}")
                    print("-" * 66)

                patient_logs[global_i]["turns"].append(turn_log)
                patient_logs[global_i]["total_turns"] = turn + 1

                is_diagnosis = False
                predicted_dx = ""

                # 1. Condition for SFT: State explicitly marks action_type as diagnosis
                if is_sft and parsed_state:
                    try:
                        import json
                        state_obj = json.loads(parsed_state)
                        if state_obj.get("action_type", "").lower() == "diagnosis":
                            is_diagnosis = True
                            # Try to cleanly extract via DIAGNOSIS: string, else just use the text
                            if "DIAGNOSIS:" in doc_response:
                                predicted_dx = doc_response.split("DIAGNOSIS:")[-1].strip()
                            else:
                                predicted_dx = doc_response.strip()
                    except:
                        pass

                # 2. Condition for Base model (or fallback): Text contains DIAGNOSIS:
                if "DIAGNOSIS:" in doc_response and not is_diagnosis:
                    is_diagnosis = True
                    predicted_dx = doc_response.split("DIAGNOSIS:")[-1].strip()

                if is_diagnosis:
                    patient_logs[global_i]["model_diagnosis"] = predicted_dx
                    print(f"\n[!!] Conversation Terminated. Diagnosis recorded: {predicted_dx}\n")
                else:
                    next_active.append(original_i)
                    p_prompt = tokenizer.apply_chat_template([
                        {"role": "system", "content": PATIENT_SYSTEM_PROMPT.format(symptoms=current_batch_data[original_i]['combined_symptoms_text'])},
                        {"role": "user", "content": f"Doctor: {doc_response}"}
                    ], tokenize=False, add_generation_prompt=True)
                    patient_reply_prompts.append(p_prompt)
                    patient_reply_indices.append(original_i)

            # --- Generate Patient Replies ---
            if patient_reply_prompts:
                patient_outputs = llm.generate(patient_reply_prompts, patient_sampling_params, use_tqdm=True)
                for idx_in_active, out in enumerate(patient_outputs):
                    original_i = patient_reply_indices[idx_in_active]
                    global_i = batch_start + original_i
                    reply = out.outputs[0].text.strip()
                    current_queries[original_i] = reply 
                    if not is_sft:
                        messages[original_i].append({"role": "user", "content": reply})

                    print(f"\n---------- PATIENT TURN {turn+1} | PATIENT {global_i} ----------")
                    print(f"[Spoken Response]:\n{reply}")
                    print("-" * 66)

            active_indices = next_active

    # --- LLM Judge Evaluation ---
    print(f"\nEvaluating final diagnoses with LLM judge for {'SFT' if is_sft else 'Base'} model...")
    judge_sampling_params = SamplingParams(temperature=0.0, max_tokens=10, stop_token_ids=terminators)
    judge_prompts = []
    evaluate_indices = []
    
    for i, p_log in enumerate(patient_logs):
        if p_log["model_diagnosis"] != "None":
            target = p_log["target_disease"]
            predicted = p_log["model_diagnosis"]
            
            prompt = tokenizer.apply_chat_template([
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Ground Truth: {target}\nDoctor Response: {predicted}"}
            ], tokenize=False, add_generation_prompt=True)
            judge_prompts.append(prompt)
            evaluate_indices.append(i)
            
    if judge_prompts:
        judge_outputs = llm.generate(judge_prompts, judge_sampling_params, use_tqdm=True)
        for idx, out in enumerate(judge_outputs):
            global_i = evaluate_indices[idx]
            result_text = out.outputs[0].text.strip()
            is_correct = "YES" in result_text.upper()
            
            patient_logs[global_i]["is_correct"] = is_correct
            patient_logs[global_i]["judge_response"] = result_text
            
            target = patient_logs[global_i]["target_disease"]
            predicted = patient_logs[global_i]["model_diagnosis"]
            print(f"\n{'='*50}")
            print(f"[Judge Result | Patient {global_i}]")
            print(f"Ground Truth: {target}")
            print(f"Doctor Diagnosis: {predicted}")
            print(f"LLM Decision: {'CORRECT' if is_correct else 'INCORRECT'} (Raw: {result_text})")
            print(f"{'='*50}")

    # --- Memory Cleanup ---
    print(f"Cleaning up VRAM for {'SFT' if is_sft else 'Base'} model...")
    del llm
    destroy_model_parallel()
    gc.collect()
    torch.cuda.empty_cache()

    return patient_logs

# --- Execution ---

# 1. Run Base Model Phase
base_logs = run_evaluation_phase(BASE_MODEL_ID, is_sft=False, patient_data=patient_data)
with open(BASE_OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(base_logs, f, indent=4)
print(f"Base logs saved to {BASE_OUTPUT_FILE}")

# 2. Run Merged SFT Model Phase
sft_logs = run_evaluation_phase(SFT_MODEL_PATH, is_sft=True, patient_data=patient_data)
with open(SFT_OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(sft_logs, f, indent=4)
print(f"SFT logs saved to {SFT_OUTPUT_FILE}")

# --- Final Metrics ---
base_correct = sum([1 for p in base_logs if p["is_correct"]])
sft_correct = sum([1 for p in sft_logs if p["is_correct"]])

print(f"\nEvaluation complete.")
print(f"Base Model Win Rate: {(base_correct / NUM_PATIENTS) * 100}%")
print(f"SFT Model Win Rate: {(sft_correct / NUM_PATIENTS) * 100}%")