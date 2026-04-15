import json

input_path = "./multi_turn_dataset.json"
output_path = "processed_dataset.json"

with open(input_path, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

processed_data = []

for patient in raw_data:
    prev_doctor_text = "None"
    for turn in patient.get("turns", []):
        input_msg = turn.get("input_patient_message", "")
        # prev_state is already a string in your JSON
        prev_state = turn.get("input_previous_state", "")
        
        # updated_state is a dictionary, so we convert it to a JSON string
        updated_state = json.dumps(turn.get("output_updated_state", {}))
        doctor_text = turn.get("output_doctor_text", "")

        x = f"<|prev_agent_start|>{prev_doctor_text}<|prev_agent_end|><|user_start|>{input_msg}<|user_end|><|state_start|>{prev_state}<|state_end|>"
        y = f"<|state_start|>{updated_state}<|state_end|><|agent_start|>{doctor_text}<|agent_end|>"

        processed_data.append({"x": x, "y": y})
        
        prev_doctor_text = doctor_text

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(processed_data, f, indent=4)

print(f"Successfully processed {len(processed_data)} pairs and saved to {output_path}")