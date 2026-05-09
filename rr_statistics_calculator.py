#!/usr/bin/env python3
"""
Manually compute RR@k statistics for GHL_BD on three datasets.
Values are taken from log files.
"""

import numpy as np

def calculate_statistics(data_list):
    """Compute mean and sample standard deviation."""
    if not data_list:
        return 0.0, 0.0
    
    mean = np.mean(data_list)
    std = np.std(data_list, ddof=1)  # sample standard deviation
    return mean, std

def main():
    print("=" * 80)
    print("GHL_BD RR@k statistics on three datasets")
    print("=" * 80)
    
    # Spark — 5 runs, from logs
    spark_data = {
        1: [0.3210, 0.3333, 0.2716, 0.3333, 0.3086],
        2: [0.4568, 0.4198, 0.3951, 0.4444, 0.3827],
        3: [0.4691, 0.4568, 0.4691, 0.4444, 0.4321],
        4: [0.5062, 0.4568, 0.4938, 0.4691, 0.4815],
        5: [0.5062, 0.4815, 0.5185, 0.4815, 0.5062],
        10: [0.5432, 0.5309, 0.5432, 0.5432, 0.5679],
        15: [0.5802, 0.5556, 0.6049, 0.5679, 0.5926],
        20: [0.5926, 0.5926, 0.6296, 0.6049, 0.6173]
    }
    
    # Hadoop — 5 runs, from logs
    hadoop_data = {
        1: [0.4130, 0.4783, 0.4783, 0.3587, 0.3804],
        2: [0.4783, 0.5326, 0.5326, 0.4674, 0.4457],
        3: [0.5435, 0.5652, 0.5652, 0.5217, 0.4783],
        4: [0.6087, 0.6087, 0.6196, 0.5543, 0.5326],
        5: [0.6304, 0.6196, 0.6196, 0.5978, 0.5435],
        10: [0.6630, 0.6630, 0.6630, 0.6630, 0.5870],
        15: [0.6848, 0.6848, 0.6848, 0.6848, 0.6196],
        20: [0.6957, 0.6957, 0.6957, 0.6848, 0.6630]
    }
    
    # Kibana — 5 runs, from logs
    kibana_data = {
        1: [0.2989, 0.3098, 0.3152, 0.3098, 0.3043],
        2: [0.4293, 0.4022, 0.3859, 0.4293, 0.4130],
        3: [0.5163, 0.4674, 0.4511, 0.4891, 0.4891],
        4: [0.5435, 0.5326, 0.5000, 0.5489, 0.5163],
        5: [0.5761, 0.5652, 0.5435, 0.5652, 0.5652],
        10: [0.6304, 0.6522, 0.6141, 0.6359, 0.6467],
        15: [0.6685, 0.6848, 0.6739, 0.6576, 0.6957],
        20: [0.7065, 0.7174, 0.6902, 0.6902, 0.7065]
    }
    
    datasets = {
        'spark': spark_data,
        'hadoop': hadoop_data,
        'kibana': kibana_data
    }
    
    k_values = [1, 2, 3, 4, 5, 10, 15, 20]
    
    # Compute statistics
    results = {}
    
    for dataset_name, data in datasets.items():
        print(f"\n{dataset_name.upper()} dataset:")
        print("-" * 50)
        
        dataset_results = {}
        
        for k in k_values:
            if k in data:
                # Drop zeros; use valid values only
                valid_data = [x for x in data[k] if x > 0]
                if valid_data:
                    mean, std = calculate_statistics(valid_data)
                    dataset_results[k] = {'mean': mean, 'std': std, 'values': valid_data}
                    print(f"RR@{k}: {mean:.4f} ± {std:.4f} (n={len(valid_data)})")
                else:
                    dataset_results[k] = {'mean': 0.0, 'std': 0.0, 'values': []}
                    print(f"RR@{k}: No data")
            else:
                dataset_results[k] = {'mean': 0.0, 'std': 0.0, 'values': []}
                print(f"RR@{k}: No data")
        
        results[dataset_name] = dataset_results
    
    # Summary table
    print("\n" + "=" * 80)
    print("Summary (mean ± std)")
    print("=" * 80)
    print(f"{'Dataset':<10} {'RR@1':<12} {'RR@2':<12} {'RR@3':<12} {'RR@4':<12} {'RR@5':<12} {'RR@10':<12} {'RR@15':<12} {'RR@20':<12}")
    print("-" * 80)
    
    for dataset_name in ['spark', 'hadoop', 'kibana']:
        if dataset_name in results:
            row = [dataset_name.upper()]
            for k in k_values:
                if k in results[dataset_name]:
                    mean = results[dataset_name][k]['mean']
                    std = results[dataset_name][k]['std']
                    if mean > 0:
                        row.append(f"{mean:.4f}±{std:.4f}")
                    else:
                        row.append("N/A")
                else:
                    row.append("N/A")
            print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<12} {row[5]:<12} {row[6]:<12} {row[7]:<12} {row[8]:<12}")
    
    # Save results
    save_results(results)
    
    print(f"\nDone. Results saved to 'rr_statistics_results.txt'")

def save_results(results):
    """Write results to file."""
    with open('rr_statistics_results.txt', 'w', encoding='utf-8') as f:
        f.write("GHL_BD RR@k statistics report (three datasets)\n")
        f.write("=" * 80 + "\n\n")
        
        # Summary table
        f.write("Summary table (mean ± std):\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Dataset':<10} {'RR@1':<12} {'RR@2':<12} {'RR@3':<12} {'RR@4':<12} {'RR@5':<12} {'RR@10':<12} {'RR@15':<12} {'RR@20':<12}\n")
        f.write("-" * 80 + "\n")
        
        for dataset_name in ['spark', 'hadoop', 'kibana']:
            if dataset_name in results:
                row = [dataset_name.upper()]
                for k in [1, 2, 3, 4, 5, 10, 15, 20]:
                    if k in results[dataset_name]:
                        result = results[dataset_name][k]
                        if result['mean'] > 0:
                            row.append(f"{result['mean']:.4f}±{result['std']:.4f}")
                        else:
                            row.append("N/A")
                    else:
                        row.append("N/A")
                f.write(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<12} {row[5]:<12} {row[6]:<12} {row[7]:<12} {row[8]:<12}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Detailed results:\n")
        f.write("=" * 80 + "\n\n")
        
        for dataset_name in ['spark', 'hadoop', 'kibana']:
            if dataset_name in results:
                f.write(f"{dataset_name.upper()} dataset:\n")
                f.write("-" * 40 + "\n")
                
                for k in [1, 2, 3, 4, 5, 10, 15, 20]:
                    if k in results[dataset_name]:
                        result = results[dataset_name][k]
                        if result['mean'] > 0:
                            f.write(f"RR@{k}: {result['mean']:.4f} ± {result['std']:.4f} (n={len(result['values'])})\n")
                            f.write(f"  Raw values: {result['values']}\n")
                        else:
                            f.write(f"RR@{k}: No data\n")
                    else:
                        f.write(f"RR@{k}: No data\n")
                f.write("\n")

if __name__ == "__main__":
    main()
