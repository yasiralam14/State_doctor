import json
import sys

def convert_to_readable(input_file):
    output_file = input_file.replace('.jsonl', '.json')
    data = []
    
    # Read the unreadable .jsonl file
    with open(input_file, 'r') as f:
        for line in f:
            data.append(json.loads(line))
            
    # Save it as a properly indented .json file
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"Success! Readable file saved as: {output_file}")

convert_to_readable('multi_turn_dataset.jsonl')