import json
import statistics
import sys
import json
import statistics
import sys
from collections import Counter

def analyze_turn_percentiles(filename):
    # Read the JSON dataset
    with open(filename, 'r') as f:
        data = json.load(f)
        
    # Extract the length of the 'turns' list for each dictionary
    lengths = [len(item.get("turns", [])) for item in data]
    pathologies = [item.get("target_pathology", "Unknown") for item in data]
    
    if not lengths:
        print("No 'turns' data found.")
        return
        
    print(f"Total records: {len(lengths)}")
    print(f"Min turns: {min(lengths)}")
    print(f"Max turns: {max(lengths)}")
    print(f"Average turns: {statistics.mean(lengths):.2f}")
    
    # Calculate percentiles using the built-in statistics module
    if len(lengths) >= 2:
        # n=100 splits data into 100 intervals, generating 99 percentiles
        p = statistics.quantiles(lengths, n=100)
        
        print("\n--- Turn Count Percentiles ---")
        print(f"25th Percentile: {p[24]}")
        print(f"30th Percentile: {p[29]}")
        print(f"34th Percentile (Median): {p[34]}")
        print(f"40th Percentile: {p[39]}")
        print(f"45th Percentile: {p[44]}")
        print(f"50th Percentile (Median): {p[49]}")
        print(f"75th Percentile: {p[74]}")
        print(f"90th Percentile: {p[89]}")
        print(f"95th Percentile: {p[94]}")
        print(f"99th Percentile: {p[98]}")
    else:
        print("\nNot enough data to calculate percentiles.")
        
    print("\n=== Target Pathology Statistics ===")
    if pathologies:
        # Count the occurrences of each pathology
        pathology_counts = Counter(pathologies)
        print(f"Total unique pathologies: {len(pathology_counts)}\n")
        
        print(f"{'Pathology':<30} | {'Count':<6} | {'Percentage'}")
        print("-" * 55)
        
        # Print them ordered from most frequent to least frequent
        for pathology, count in pathology_counts.most_common():
            percentage = (count / len(pathologies)) * 100
            print(f"{pathology:<30} | {count:<6} | {percentage:.1f}%")
    else:
        print("No 'target_pathology' data found.")

analyze_turn_percentiles('multi_turn_dataset.json')