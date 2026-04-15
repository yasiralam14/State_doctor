import json

def process_diagnosis_turns(input_filepath, output_filepath):
    with open(input_filepath, 'r') as f:
        data = json.load(f)

    for case in data:
        for turn in case.get('turns', []):
            state = turn.get('output_updated_state', {})
            
            if state.get('action_type') == 'diagnosis':
                differential_diagnoses = state.get('differential_diagnoses', [])
                
                if differential_diagnoses:
                    target_diagnosis = differential_diagnoses[0]
                    turn['output_doctor_text'] = f"DIAGNOSIS: {target_diagnosis}"

    with open(output_filepath, 'w') as f:
        json.dump(data, f, indent=4)

# Execute the function
process_diagnosis_turns('corrected_multi_turn_dataset.json', 'modified_multi_turn_dataset.json')