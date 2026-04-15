import json
import pandas as pd
import ast
import random
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
# --- Configuration ---
MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct-AWQ"
MAX_TURNS = 25 
TARGET_SUCCESSES = 1000
BATCH_SIZE = 128
OUTPUT_FILE = "multi_turn_dataset.jsonl"

# --- Load Data ---
print("Loading data...")
with open("release_evidences.json") as f: 
    evidence_dict = json.load(f)
with open("release_conditions.json") as f: 
    conditions_dict = json.load(f)
df = pd.read_csv("release_train_patients.csv")

print("Initializing vLLM...")
llm = LLM(
    model=MODEL_PATH, 
    trust_remote_code=True, 
    max_model_len=8192, 
    tensor_parallel_size=1,
    gpu_memory_utilization=0.8, 
    max_num_seqs=BATCH_SIZE,            
    enforce_eager=False          
)
tokenizer = llm.get_tokenizer()

# MODIFICATION: Defined a strict JSON Schema to enforce output structure natively in vLLM.
# This eliminates regex parsing and guarantees the dataset format.
STATE_SCHEMA = {
    "type": "object",
    "properties": {
        "updated_state": {
            "type": "object",
            "properties": {
                "patient_profile": {"type": "string"},
                "chief_complaint": {"type": "string"},
                "positive_findings": {"type": "array", "items": {"type": "string"}},
                "negative_findings": {"type": "array", "items": {"type": "string"}},
                "clinical_reasoning": {"type": "string"},
                "memory_verification": {"type": "string"},
                "differential_diagnoses": {"type": "array", "items": {"type": "string"}},
                "next_step_objective": {"type": "string"},
                "action_type": {"type": "string", "enum": ["question", "diagnosis"]}
            },
            "required": ["patient_profile", "chief_complaint", "positive_findings", "negative_findings", "clinical_reasoning", "memory_verification", "differential_diagnoses", "next_step_objective", "action_type"]
        },
        "spoken_text": {"type": "string"}
    },
    "required": ["updated_state", "spoken_text"]
}

structured_params = StructuredOutputsParams(json=json.dumps(STATE_SCHEMA))
sampling_params = SamplingParams(
    temperature=0.1, 
    max_tokens=1500,
    structured_outputs=structured_params
)

patient_sampling_params = SamplingParams(
    temperature=0.1, 
    max_tokens=150 # Shorter max_tokens since the patient gives 1-sentence replies
)

rephrase_sampling_params = SamplingParams(
    temperature=0.3,
    max_tokens=50
)

# Extract full lists for prompts
all_conditions_list = [v.get('cond-name-eng', k) for k, v in conditions_dict.items()]
all_evidence_keys = list(evidence_dict.keys())

def format_evidence_text(evidence_list):
    translated = []
    for item in evidence_list:
        parts = item.split("_@_")
        code = parts[0]
        base_text = evidence_dict.get(code, {}).get("question_en", code) 
        if len(parts) > 1:
            val_code = parts[1]
            val_text = evidence_dict.get(code, {}).get("value_meaning", {}).get(val_code, {}).get("en", val_code)
            translated.append(f"{base_text}: {val_text}")
        else:
            translated.append(base_text)
    return ", ".join(translated)

# --- Improved Prompts ---
DOCTOR_SYSTEM_PROMPT = """You are an expert diagnostic AI. 

ALLOWED DIAGNOSES LIST:
{all_conditions}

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

formatted_doctor_sys_prompt = DOCTOR_SYSTEM_PROMPT.format(all_conditions=", ".join(all_conditions_list))

PATIENT_SYSTEM_PROMPT = """You are a patient answering a doctor's questions.
Here are the ONLY symptoms you are experiencing: 
{actual_evidences}

RULES:
1. If the doctor asks about a symptom on your list, confirm it naturally.
2. If the doctor asks about a symptom NOT on your list, you MUST firmly deny having it.
3. Be brief. Respond in exactly one sentence."""

# --- Batched Generation Loop ---
successes = 0

with open(OUTPUT_FILE, "a") as f:
    pass

print("Starting batched generation...")
# Iterate over dataset in chunks
for batch_start in range(0, len(df), BATCH_SIZE):
    if successes >= TARGET_SUCCESSES:
        break
        
    batch_df = df.iloc[batch_start:batch_start + BATCH_SIZE]
    active_patients = []
    
    rephrase_prompts = []
    for _, row in batch_df.iterrows():
        raw_initial = format_evidence_text([row['INITIAL_EVIDENCE']])
        prompt = f"Rewrite this medical questionnaire item into a natural, brief, first-person patient complaint.\nQuestionnaire Item: '{raw_initial}'\nRewritten Patient Statement:"
        messages = [{"role": "system", "content": "You are a helpful assistant that writes realistic patient dialogue."}, 
                    {"role": "user", "content": prompt}]
        rephrase_prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    
    rephrase_outputs = llm.generate(rephrase_prompts, rephrase_sampling_params, use_tqdm=False)
    rephrased_complaints = [out.outputs[0].text.strip().strip('"') for out in rephrase_outputs]

    # Initialize batch
    for i, (idx, row) in enumerate(batch_df.iterrows()):
        evidences = ast.literal_eval(row['EVIDENCES'])
        initial_evidence = row['INITIAL_EVIDENCE']
        target_pathology = row['PATHOLOGY']
        pathology_name = conditions_dict.get(target_pathology, {}).get('cond-name-eng', target_pathology)
        rephrased_initial_msg = rephrased_complaints[i]
        if rephrased_initial_msg not in evidences:
            evidences.append(initial_evidence)
        
        initial_text = format_evidence_text([initial_evidence])
            
        patient_msgs = [{"role": "system", "content": PATIENT_SYSTEM_PROMPT.format(actual_evidences=format_evidence_text(evidences))}]
        initial_patient_msg = f"Doctor, I am coming in because: {rephrased_initial_msg}"
        patient_msgs.append({"role": "assistant", "content": initial_patient_msg})
        
        active_patients.append({
            "idx": idx,
            "target_pathology": target_pathology,
            "pathology_name": pathology_name,
            "patient_messages": patient_msgs,
            "current_patient_msg": initial_patient_msg,
            "conversation_log": [],
            "current_state": {
                "patient_profile": "", "chief_complaint": "", "positive_findings": [], "negative_findings": [],
                "differential_diagnoses": [], "memory_verification": "Initial intake.", 
                "clinical_reasoning": "Need to gather basic facts.", "next_step_objective": "Elaborate on chief complaint.",
                "action_type": "question"
            }
        })

    turn_count = 1
    # Process the active batch until all reach diagnosis or MAX_TURNS
    while active_patients and turn_count <= MAX_TURNS:
        print(f"--- Batch starting at index {batch_start} | Turn {turn_count} | Active Patients: {len(active_patients)} ---")
        
        # 1. Prepare Doctor Prompts
        doctor_prompts = []
        for p in active_patients:
            # MODIFICATION: Removed the "TRAINING HINT" and "EXPECTED ACTION_TYPE" from the prompt.
            # The model is now forced to logically derive the next question based entirely on the state.
            prev_doc_msg = p["conversation_log"][-1]["output_doctor_text"] if p["conversation_log"] else "N/A - Initial Intake"
            doc_input = f"PREVIOUS STATE:\n{json.dumps(p['current_state'], indent=2)}\n\nPREVIOUS DOCTOR MESSAGE:\n{prev_doc_msg}\n\nPATIENT MESSAGE:\n{p['current_patient_msg']}"
            
            p["_last_doc_input"] = doc_input # Save for logging
            messages = [{"role": "system", "content": formatted_doctor_sys_prompt}, {"role": "user", "content": doc_input}]
            doctor_prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            
        # 2. Generate Doctor Responses
        # MODIFICATION: Set use_tqdm=False to prevent terminal clutter/IO bottlenecks during large batched generation.
        doctor_outputs = llm.generate(doctor_prompts, sampling_params, use_tqdm=False) 
        
        next_active_patients = []
        patient_reply_prompts = []
        patient_reply_mappings = [] 
        
        # 3. Parse and Log
        for p, out in zip(active_patients, doctor_outputs):
            response_text = out.outputs[0].text
            
            # MODIFICATION: Replaced regex parsing with strict json.loads since guided_json guarantees validity.
            try:
                parsed = json.loads(response_text)
            except json.JSONDecodeError:
                print(f"Patient {p['idx']} dropped due to JSON parse failure despite guided decoding.")
                continue 
                
            p["current_state"] = parsed["updated_state"]
            doctor_spoken_text = parsed.get("spoken_text", "Could you tell me more?")
            
            p["conversation_log"].append({
                "input_patient_message": p["current_patient_msg"],
                "input_previous_state": p["_last_doc_input"].split("PREVIOUS STATE:\n")[1].split("\n\nPATIENT MESSAGE:")[0],
                "output_updated_state": p["current_state"],
                "output_doctor_text": doctor_spoken_text
            })
            
            is_diagnosis = p["current_state"].get("action_type") == "diagnosis"
            
            if is_diagnosis:
                # MODIFICATION: Removed ground-truth injection. 
                # We now verify if the model organically arrived at the correct diagnosis.
                # If it failed, the trajectory is discarded to ensure dataset purity.
                differentials = p["current_state"].get("differential_diagnoses", [])
                if len(differentials) > 0 and p["pathology_name"] == differentials[0]:
                    trajectory_data = {
                        "patient_id": p["idx"], 
                        "target_pathology": p["target_pathology"], 
                        "turns": p["conversation_log"]
                    }
                    with open(OUTPUT_FILE, "a") as f:
                        f.write(json.dumps(trajectory_data) + "\n")
                    successes += 1
                    if successes % 10 == 0:
                        print(f"*** Total Quality Successes: {successes}/{TARGET_SUCCESSES} ***")
                else:
                    print(f"Trajectory {p['idx']} discarded: Failed to correctly diagnose {p['pathology_name']}.")
            else:
                next_active_patients.append(p)
                p["patient_messages"].append({"role": "user", "content": doctor_spoken_text})
                patient_reply_prompts.append(tokenizer.apply_chat_template(p["patient_messages"], tokenize=False, add_generation_prompt=True))
                patient_reply_mappings.append(p)
                
        # 4. Generate Patient Simulator Responses
        if patient_reply_prompts:
            patient_outputs = llm.generate(patient_reply_prompts, patient_sampling_params, use_tqdm=False)
            for p, out in zip(patient_reply_mappings, patient_outputs):
                p["current_patient_msg"] = json.loads(out.outputs[0].text).get("spoken_text", out.outputs[0].text.strip()) if "{" in out.outputs[0].text else out.outputs[0].text.strip()
                p["patient_messages"].append({"role": "assistant", "content": p["current_patient_msg"]})
                
        active_patients = next_active_patients
        turn_count += 1

print(f"Generation complete. {successes} examples saved to {OUTPUT_FILE}.")