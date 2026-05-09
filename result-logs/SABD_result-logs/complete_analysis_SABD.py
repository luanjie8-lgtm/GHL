#!/usr/bin/env python3
import glob
import re
import json
import numpy as np
import os
from datetime import datetime


def extract_results_from_log(log_file):
    """Extract results from a log file."""
    results = {}
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Extract various metrics
        patterns = {
            'RR@1': r"'k': 1, 'rate': ([0-9.]+)",
            'RR@5': r"'k': 5, 'rate': ([0-9.]+)",
            'RR@10': r"'k': 10, 'rate': ([0-9.]+)",
            'RR@20': r"'k': 20, 'rate': ([0-9.]+)",
            'MAP': r"'MAP', 'value': ([0-9.]+)"
        }

        for metric, pattern in patterns.items():
            match = re.search(pattern, content)
            if match:
                results[metric] = float(match.group(1))
            else:
                results[metric] = None

        return results
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
        return None


def get_recent_logs(num_logs_per_dataset=5):
    """Get recent log files for three datasets — Hadoop first."""
    datasets = ['hadoop', 'spark', 'kibana']  # Hadoop listed first
    all_log_files = []
    
    for dataset in datasets:
        # Find log files for each dataset
        pattern = f'result-logs/sabd_{dataset}_*.log'
        dataset_logs = glob.glob(pattern)
        
        if dataset_logs:
            # Sort by mtime, take the most recent N
            dataset_logs.sort(key=os.path.getmtime, reverse=True)
            recent_logs = dataset_logs[:num_logs_per_dataset]
            all_log_files.extend(recent_logs)
            print(f"🔍 Found {len(dataset_logs)} {dataset.upper()} log file(s); selected the {len(recent_logs)} most recent")
        else:
            print(f"❌ No {dataset.upper()} log files found")
    
    if not all_log_files:
        print("❌ No log files found")
        return []
    
    # Sort by dataset priority, then by modification time
    def sort_key(log_file):
        dataset_name = log_file.split('_')[1] if '_' in log_file else 'unknown'
        dataset_priority = {'hadoop': 0, 'spark': 1, 'kibana': 2}.get(dataset_name, 3)
        mod_time = os.path.getmtime(log_file)
        return (dataset_priority, -mod_time)  # negative for descending mtime
    
    all_log_files.sort(key=sort_key)
    
    print(f"\n📅 Selected {len(all_log_files)} file(s) total (Hadoop first):")
    for i, log_file in enumerate(all_log_files, 1):
        mod_time = datetime.fromtimestamp(os.path.getmtime(log_file))
        dataset_name = log_file.split('_')[1]  # dataset name from path
        print(f"  {i}. {log_file} ({dataset_name.upper()}, modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')})")
    
    return all_log_files


def extract_all_results(log_files):
    """Extract results from all log files."""
    print("\n" + "=" * 70)
    print("📊 Auto-extracted results:")
    print("=" * 70)

    all_results = []
    dataset_results = {'hadoop': [], 'spark': [], 'kibana': []}

    for i, log_file in enumerate(log_files, 1):
        # Dataset name from filename
        dataset_name = log_file.split('_')[1] if '_' in log_file else 'unknown'
        
        print(f"\nRun {i}: {log_file} ({dataset_name.upper()})")
        results = extract_results_from_log(log_file)

        if results:
            # Attach dataset and log path to each result dict
            results['dataset'] = dataset_name
            results['log_file'] = log_file
            
            print(f"  ✅ RR@1:  {results.get('RR@1', 'N/A'):.4f}" if results.get('RR@1') else "  ❌ RR@1:  N/A")
            print(f"  ✅ RR@5:  {results.get('RR@5', 'N/A'):.4f}" if results.get('RR@5') else "  ❌ RR@5:  N/A")
            print(f"  ✅ RR@10: {results.get('RR@10', 'N/A'):.4f}" if results.get('RR@10') else "  ❌ RR@10: N/A")
            print(f"  ✅ RR@20: {results.get('RR@20', 'N/A'):.4f}" if results.get('RR@20') else "  ❌ RR@20: N/A")
            print(f"  ✅ MAP:   {results.get('MAP', 'N/A'):.4f}" if results.get('MAP') else "  ❌ MAP:   N/A")
            
            all_results.append(results)
            dataset_results[dataset_name].append(results)
        else:
            print("  ❌ Failed to extract results")

    return all_results, dataset_results


def calculate_statistics(results):
    """Compute summary statistics."""
    metrics = ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']
    stats = {}

    for metric in metrics:
        values = [r[metric] for r in results if r[metric] is not None]
        if values:
            stats[metric] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'cv': np.std(values) / np.mean(values) * 100 if np.mean(values) > 0 else 0,
                'count': len(values)
            }
        else:
            stats[metric] = None

    return stats


def save_results(dataset_results, log_files):
    """Save results to disk — one file per dataset."""
    if not any(dataset_results.values()):
        print("❌ No results to save")
        return

    # One file per dataset — Hadoop first
    for dataset in ['hadoop', 'spark', 'kibana']:
        if dataset_results[dataset]:
            # Plain text
            txt_filename = f'sabd_results_{dataset}.txt'
            with open(txt_filename, 'w', encoding='utf-8') as f:
                f.write(f"SABD {dataset.upper()} dataset experiment results\n")
                f.write("=" * 50 + "\n")
                f.write(f"Extraction time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Dataset: {dataset.upper()}\n")
                f.write(f"Number of runs: {len(dataset_results[dataset])}\n\n")
                
                for i, results in enumerate(dataset_results[dataset], 1):
                    f.write(f"Run {i} ({results.get('log_file', 'unknown')}):\n")
                    f.write(f"  RR@1:  {results.get('RR@1', 'N/A'):.4f}\n" if results.get('RR@1') else "  RR@1:  N/A\n")
                    f.write(f"  RR@5:  {results.get('RR@5', 'N/A'):.4f}\n" if results.get('RR@5') else "  RR@5:  N/A\n")
                    f.write(f"  RR@10: {results.get('RR@10', 'N/A'):.4f}\n" if results.get('RR@10') else "  RR@10: N/A\n")
                    f.write(f"  RR@20: {results.get('RR@20', 'N/A'):.4f}\n" if results.get('RR@20') else "  RR@20: N/A\n")
                    f.write(f"  MAP:   {results.get('MAP', 'N/A'):.4f}\n" if results.get('MAP') else "  MAP:   N/A\n")
                    f.write("\n")

            print(f"💾 {dataset.upper()} results saved to: {txt_filename}")

            # JSON
            json_filename = f'sabd_results_{dataset}.json'
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump({
                    'model': 'SABD',
                    'dataset': dataset,
                    'experiments': len(dataset_results[dataset]),
                    'extraction_time': datetime.now().isoformat(),
                    'results': dataset_results[dataset]
                }, f, indent=2, ensure_ascii=False)

            print(f"💾 {dataset.upper()} JSON results saved to: {json_filename}")
        else:
            print(f"❌ No data for {dataset.upper()} dataset; skipping file generation")


def display_detailed_results(all_results, dataset_results):
    """Print detailed results grouped by dataset."""
    print("\n" + "=" * 80)
    print("📊 Detailed results (grouped by dataset):")
    print("=" * 80)

    # Per dataset — Hadoop first
    for dataset in ['hadoop', 'spark', 'kibana']:
        if dataset_results[dataset]:
            print(f"\n{'='*60}")
            print(f"Dataset: {dataset.upper()}")
            print(f"{'='*60}")
            
            for i, result in enumerate(dataset_results[dataset], 1):
                print(f"Run {i} ({result.get('log_file', 'unknown')}):")
                print(f"  RR@1:  {result['RR@1']:.4f}" if result['RR@1'] else "  RR@1:  N/A")
                print(f"  RR@5:  {result['RR@5']:.4f}" if result['RR@5'] else "  RR@5:  N/A")
                print(f"  RR@10: {result['RR@10']:.4f}" if result['RR@10'] else "  RR@10: N/A")
                print(f"  RR@20: {result['RR@20']:.4f}" if result['RR@20'] else "  RR@20: N/A")
                print(f"  MAP:   {result['MAP']:.4f}" if result['MAP'] else "  MAP:   N/A")
                print()
        else:
            print(f"\n{'='*60}")
            print(f"Dataset: {dataset.upper()} — no data")
            print(f"{'='*60}")


def display_statistics(dataset_results):
    """Print statistics — computed per dataset."""
    print("=" * 80)
    print("📈 Statistical analysis (per dataset):")
    print("=" * 80)

    for dataset in ['hadoop', 'spark', 'kibana']:
        if dataset_results[dataset]:
            print(f"\n{'='*60}")
            print(f"Dataset: {dataset.upper()}")
            print(f"{'='*60}")
            
            stats = calculate_statistics(dataset_results[dataset])
            
            print(f"{'Metric':<8} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10} {'CV %':<10} {'Count':<8}")
            print("-" * 60)

            for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
                if stats[metric]:
                    stat = stats[metric]
                    print(
                        f"{metric:<8} {stat['mean']:<10.4f} {stat['std']:<10.4f} {stat['min']:<10.4f} {stat['max']:<10.4f} {stat['cv']:<10.2f}% {stat['count']:<8}")
                else:
                    print(f"{metric:<8} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<8}")
        else:
            print(f"\n{'='*60}")
            print(f"Dataset: {dataset.upper()} — no data")
            print(f"{'='*60}")


def display_conclusions(dataset_results):
    """Print conclusions — per dataset."""
    print("\n" + "=" * 80)
    print("🎯 Conclusions (per dataset):")
    print("=" * 80)

    for dataset in ['hadoop', 'spark', 'kibana']:
        if dataset_results[dataset]:
            print(f"\n{'='*60}")
            print(f"Dataset: {dataset.upper()}")
            print(f"{'='*60}")
            
            stats = calculate_statistics(dataset_results[dataset])
            
            for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
                if stats[metric]:
                    stat = stats[metric]
                    cv = stat['cv']
                    if cv < 1:
                        stability = "very stable"
                    elif cv < 3:
                        stability = "stable"
                    elif cv < 5:
                        stability = "moderately stable"
                    else:
                        stability = "unstable"

                    print(f"✅ {metric}: {stat['mean']:.4f} ± {stat['std']:.4f} ({stability}, CV={cv:.2f}%)")
                else:
                    print(f"❌ {metric}: Data unavailable")
        else:
            print(f"\n{'='*60}")
            print(f"Dataset: {dataset.upper()} — no data")
            print(f"{'='*60}")


def save_analysis_report(dataset_results):
    """Write per-dataset analysis reports — Hadoop first."""
    for dataset in ['hadoop', 'spark', 'kibana']:
        if dataset_results[dataset]:
            report_filename = f'sabd_analysis_report_{dataset}.txt'
            with open(report_filename, 'w', encoding='utf-8') as f:
                f.write(f"SABD {dataset.upper()} dataset experiment analysis report\n")
                f.write("=" * 60 + "\n")
                f.write(f"Analysis time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Dataset: {dataset.upper()}\n")
                f.write(f"Number of runs: {len(dataset_results[dataset])}\n\n")
                
                f.write("Detailed results:\n")
                f.write("-" * 40 + "\n")
                for i, result in enumerate(dataset_results[dataset], 1):
                    f.write(f"Run {i} ({result.get('log_file', 'unknown')}):\n")
                    f.write(f"  RR@1:  {result['RR@1']:.4f}\n" if result['RR@1'] else "  RR@1:  N/A\n")
                    f.write(f"  RR@5:  {result['RR@5']:.4f}\n" if result['RR@5'] else "  RR@5:  N/A\n")
                    f.write(f"  RR@10: {result['RR@10']:.4f}\n" if result['RR@10'] else "  RR@10: N/A\n")
                    f.write(f"  RR@20: {result['RR@20']:.4f}\n" if result['RR@20'] else "  RR@20: N/A\n")
                    f.write(f"  MAP:   {result['MAP']:.4f}\n" if result['MAP'] else "  MAP:   N/A\n")
                    f.write("\n")
                
                dataset_stats = calculate_statistics(dataset_results[dataset])
                f.write("Statistical analysis:\n")
                f.write("-" * 40 + "\n")
                f.write(f"{'Metric':<8} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10} {'CV %':<10} {'Count':<8}\n")
                f.write("-" * 60 + "\n")
                
                for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
                    if dataset_stats[metric]:
                        stat = dataset_stats[metric]
                        f.write(f"{metric:<8} {stat['mean']:<10.4f} {stat['std']:<10.4f} {stat['min']:<10.4f} {stat['max']:<10.4f} {stat['cv']:<10.2f}% {stat['count']:<8}\n")
                    else:
                        f.write(f"{metric:<8} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<8}\n")
                
                f.write("\nConclusions:\n")
                f.write("-" * 40 + "\n")
                for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
                    if dataset_stats[metric]:
                        stat = dataset_stats[metric]
                        cv = stat['cv']
                        if cv < 1:
                            stability = "very stable"
                        elif cv < 3:
                            stability = "stable"
                        elif cv < 5:
                            stability = "moderately stable"
                        else:
                            stability = "unstable"
                        f.write(f"✅ {metric}: {stat['mean']:.4f} ± {stat['std']:.4f} ({stability}, CV={cv:.2f}%)\n")
                    else:
                        f.write(f"❌ {metric}: Data unavailable\n")

            print(f"💾 {dataset.upper()} analysis report saved to: {report_filename}")
        else:
            print(f"❌ No data for {dataset.upper()} dataset; skipping analysis report")


def main():
    print("🚀 Auto-extracting and analyzing SABD multi-dataset experiment results...")
    print("=" * 80)

    # Step 1: recent log files
    print("📊 Step 1: Get recent log files for three datasets...")
    recent_logs = get_recent_logs(5)  # up to 5 most recent per dataset
    
    if not recent_logs:
        print("❌ No log files found")
        return

    # Step 2: extract metrics
    print("\n📊 Step 2: Extract experiment results...")
    all_results, dataset_results = extract_all_results(recent_logs)
    
    if not all_results:
        print("❌ Failed to extract any results")
        return

    # Step 3: save
    print("\n📊 Step 3: Save results...")
    save_results(dataset_results, recent_logs)

    # Step 4: detailed printout
    print("\n📊 Step 4: Display detailed results...")
    display_detailed_results(all_results, dataset_results)

    # Step 5: statistics
    print("\n📊 Step 5: Compute statistics...")
    display_statistics(dataset_results)

    # Step 6: conclusions
    print("\n📊 Step 6: Display conclusions...")
    display_conclusions(dataset_results)

    # Step 7: analysis reports
    print("\n📊 Step 7: Save analysis reports...")
    save_analysis_report(dataset_results)

    print("\n✅ Analysis complete. Generated files:")
    print("  Per-dataset outputs (Hadoop first):")
    for dataset in ['hadoop', 'spark', 'kibana']:
        if dataset_results[dataset]:
            print(f"  - sabd_results_{dataset}.txt (raw results)")
            print(f"  - sabd_results_{dataset}.json (JSON)")
            print(f"  - sabd_analysis_report_{dataset}.txt (analysis report)")

    print("\n📖 View results (Hadoop first):")
    for dataset in ['hadoop', 'spark', 'kibana']:
        if dataset_results[dataset]:
            print(f"  cat sabd_results_{dataset}.txt")
            print(f"  cat sabd_analysis_report_{dataset}.txt")


if __name__ == "__main__":
    main()
