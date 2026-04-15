import json

def remove_differential_diagnoses(data):
    for patient in data:
        for turn in patient.get("turns", []):
            
            # Process input_previous_state
            if "input_previous_state" in turn:
                prev_state = turn["input_previous_state"]
                # If it's a JSON string, parse, remove, and convert back to string
                if isinstance(prev_state, str):
                    try:
                        parsed = json.loads(prev_state)
                        parsed.pop("differential_diagnoses", None)
                        turn["input_previous_state"] = json.dumps(parsed)
                    except json.JSONDecodeError:
                        pass
                # If it's already a dictionary
                elif isinstance(prev_state, dict):
                    prev_state.pop("differential_diagnoses", None)

            # Process output_updated_state
            if "output_updated_state" in turn:
                updated_state = turn["output_updated_state"]
                # If it's a JSON string
                if isinstance(updated_state, str):
                    try:
                        parsed = json.loads(updated_state)
                        parsed.pop("differential_diagnoses", None)
                        turn["output_updated_state"] = json.dumps(parsed)
                    except json.JSONDecodeError:
                        pass
                # If it's a dictionary (as shown in your example)
                elif isinstance(updated_state, dict):
                    updated_state.pop("differential_diagnoses", None)

    return data

# Usage example assuming your JSON is loaded into a variable called `my_data`
with open('modified_multi_turn_dataset.json', 'r') as f:
    my_data = json.load(f)

cleaned_data = remove_differential_diagnoses(my_data)

with open('no_diff_multi_turn.json', 'w') as f:
    json.dump(cleaned_data, f, indent=4)