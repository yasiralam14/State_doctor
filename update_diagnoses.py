import json
import os

def update_dataset(input_file, output_file):
    print(f"Loading data from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    updated_count = 0
    for patient in data:
        target_pathology = patient.get('target_pathology', 'Unknown')
        for turn in patient.get('turns', []):
            state = turn.get('output_updated_state', {})
            
            # Check if action_type is diagnosis
            if state.get('action_type') == 'diagnosis':
                # Update the doctor's text
                turn['output_doctor_text'] = f"Diagnosis: {target_pathology}"
                updated_count += 1

    print(f"Updated {updated_count} turns where action_type == 'diagnosis'.")
    
    print(f"Saving updated data to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
        
    print("Dataset updated successfully!")

if __name__ == "__main__":
    input_path = "multi_turn_dataset.json"
    output_path = "multi_turn_dataset.json" # Saving back to the same file (in-place update)
    
    # You can change output_path to "multi_turn_dataset_updated.json" if you want to keep the original
    update_dataset(input_path, output_path)
