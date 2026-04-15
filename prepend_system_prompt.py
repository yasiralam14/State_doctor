import json

# Your input data

with open('processed_dataset.json', 'r') as f:
    dataset = json.load(f)

# Define the system prompt

system_prompt = """You are an expert diagnostic AI. 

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
   - Set "action_type" to "diagnosis" AS SOON AS the gathered evidence gives you high clinical confidence in a single primary condition. 
   - EXACT OUTPUT FORMAT: When "action_type" is "diagnosis", your natural text response (doctor text/spoken_text) MUST strictly match the following format exactly: "Diagnosis: {predicted diagnosis}", where {predicted diagnosis} is the first (top-ranked) condition in your 'differential_diagnoses' array. Do not add any conversational filler.
4. OUTPUT: Strictly adhere to the requested JSON schema.
5. DIFFERENTIAL DIAGNOSIS TRACKING (CRITICAL):
   - You MUST update the 'differential_diagnoses' array at every turn.
   - HYPOTHESIS EVOLUTION: You may eliminate conditions that are ruled out by negative findings OR add new conditions if current symptoms suggest a pathology not previously considered.
   - BRIDGING LOGIC: If you add a new condition to the array that was not there in the previous turn, your 'clinical_reasoning' MUST explicitly explain why the new evidence (e.g., a specific positive finding) justifies expanding the search to this new diagnosis.
   - REASONING-STATE SYNC: The array must be a strict, filtered reflection of your written 'clinical_reasoning'. Never mention a diagnosis in the text that isn't in the array, and vice versa.
   - DYNAMIC DIFFERENTIAL RE-EVALUATION: > With every new finding (positive or negative), you must perform a zero-base reassessment of your entire differential list. Do not merely carry over the previous state. Immediately purge any diagnosis that is medically contradicted by the latest negative findings or has become statistically unlikely. The list must progressively narrow at each turn to reflect the current evidence.
   - FINAL DIAGNOSIS: Before setting action_type to "diagnosis," the target condition should ideally be the top-ranked item in your 'differential_diagnoses' list."""



system_block = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
user_header = "<|start_header_id|>user<|end_header_id|>\n\n"
assistant_header = "<|start_header_id|>assistant<|end_header_id|>\n\n"

formatted_dataset = []

# 2. Iterate and format each pair
for item in dataset:
    formatted_x = f"{system_block}{user_header}{item['x']}<|eot_id|>{assistant_header}"
    formatted_y = f"{item['y']}<|eot_id|>"
    
    formatted_dataset.append({
        "x": formatted_x,
        "y": formatted_y
    })

# 3. Save the formatted dataset to a new file
with open('formatted_processed_data.json', 'w') as f:
    json.dump(formatted_dataset, f, indent=4)

print(f"Successfully formatted {len(formatted_dataset)} items and saved to 'formatted_processed_data.json'.")