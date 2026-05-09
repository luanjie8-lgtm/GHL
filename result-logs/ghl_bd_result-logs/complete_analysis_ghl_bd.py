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


def get_recent_logs(num_logs=10):
    """Get recent log files."""
    # First look for ghl_bd log files
    ghl_log_files = glob.glob('result-logs/ghl_bd_*.log')
    
    # If none found, search all log files
    if not ghl_log_files:
        print("🔍 No ghl_bd log files found; searching all log files...")
        all_log_files = glob.glob('result-logs/*.log')
        
        if not all_log_files:
            print("❌ No log files found")
            return []
        
        print(f"🔍 Found {len(all_log_files)} log file(s)")
        log_files = all_log_files
    else:
        print(f"🔍 Found {len(ghl_log_files)} ghl_bd log file(s)")
        log_files = ghl_log_files
    
    # Sort by mtime, take the most recent N
    log_files.sort(key=os.path.getmtime, reverse=True)
    recent_logs = log_files[:num_logs]
    
    print(f"📅 Selected the {len(recent_logs)} most recent file(s):")
    
    # Show file info including relative time
    for i, log_file in enumerate(recent_logs, 1):
        mod_time = datetime.fromtimestamp(os.path.getmtime(log_file))
        now = datetime.now()
        time_diff = now - mod_time
        hours_ago = int(time_diff.total_seconds() / 3600)
        
        # Extract service name and datetime from filename
        filename = os.path.basename(log_file)
        service_name = "unknown service"
        file_datetime = "unknown time"
        
        # Try ghl_bd_[service]_[date]-[time].log (single or double underscore)
        match = re.match(r'ghl_bd_+([^_]+)_(\d{4}-\d{2}-\d{2})-(\d{2}:\d{2}:\d{2})\.log', filename)
        if match:
            service_name = match.group(1)
            file_date = match.group(2)
            file_time = match.group(3)
            file_datetime = f"{file_date} {file_time}"
        else:
            # Try other patterns, e.g. sabd_spark_2025-09-06-13_59_13.log
            match2 = re.match(r'sabd_spark_(\d{4}-\d{2}-\d{2})-(\d{2}_\d{2}_\d{2})\.log', filename)
            if match2:
                service_name = "spark"
                file_date = match2.group(1)
                file_time = match2.group(2).replace('_', ':')
                file_datetime = f"{file_date} {file_time}"
            else:
                # Try ablation-style filename
                match3 = re.match(r'sabd_spark_ablation_([^_]+)_[^_]+_(\d{4}-\d{2}-\d{2})-(\d{2}_\d{2}_\d{2})\.log', filename)
                if match3:
                    service_name = f"spark_ablation_{match3.group(1)}"
                    file_date = match3.group(2)
                    file_time = match3.group(3).replace('_', ':')
                    file_datetime = f"{file_date} {file_time}"
        
        print(f"  {i}. {filename}")
        print(f"     Service: {service_name}, file time: {file_datetime}, relative: {hours_ago} hours ago")
    
    return recent_logs


def extract_all_results(log_files):
    """Extract results from all log files."""
    print("\n" + "=" * 70)
    print("📊 Auto-extracted results:")
    print("=" * 70)

    all_results = []

    for i, log_file in enumerate(log_files, 1):
        print(f"\nRun {i}: {log_file}")
        results = extract_results_from_log(log_file)

        if results:
            print(f"  ✅ RR@1:  {results.get('RR@1', 'N/A'):.4f}" if results.get('RR@1') else "  ❌ RR@1:  N/A")
            print(f"  ✅ RR@5:  {results.get('RR@5', 'N/A'):.4f}" if results.get('RR@5') else "  ❌ RR@5:  N/A")
            print(f"  ✅ RR@10: {results.get('RR@10', 'N/A'):.4f}" if results.get('RR@10') else "  ❌ RR@10: N/A")
            print(f"  ✅ RR@20: {results.get('RR@20', 'N/A'):.4f}" if results.get('RR@20') else "  ❌ RR@20: N/A")
            print(f"  ✅ MAP:   {results.get('MAP', 'N/A'):.4f}" if results.get('MAP') else "  ❌ MAP:   N/A")
            all_results.append(results)
        else:
            print("  ❌ Failed to extract results")

    return all_results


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


def save_results(all_results, log_files):
    """Save aggregated results to files."""
    if not all_results:
        print("❌ No results to save")
        return

    # Infer dataset type(s)
    datasets = set()
    for log_file in log_files:
        info = extract_log_file_info(log_file)
        if 'hadoop' in info['service_name'].lower():
            datasets.add('Hadoop')
        elif 'kibana' in info['service_name'].lower():
            datasets.add('Kibana')
        elif 'spark' in info['service_name'].lower():
            datasets.add('Spark')
    
    dataset_str = ', '.join(sorted(datasets)) if datasets else 'unknown datasets'

    # Save plain-text summary
    with open('experiment_results_multi_dataset.txt', 'w', encoding='utf-8') as f:
        f.write(f"{dataset_str} dataset experiment results\n")
        f.write("=" * 70 + "\n")
        f.write(f"Extraction time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset(s): {dataset_str}\n")
        f.write(f"Number of log files: {len(log_files)}\n")
        f.write(f"Successfully extracted: {len(all_results)} run(s)\n\n")

        for i, results in enumerate(all_results, 1):
            f.write(f"Run {i}:\n")
            f.write(f"  RR@1:  {results.get('RR@1', 'N/A'):.4f}\n" if results.get('RR@1') else "  RR@1:  N/A\n")
            f.write(f"  RR@5:  {results.get('RR@5', 'N/A'):.4f}\n" if results.get('RR@5') else "  RR@5:  N/A\n")
            f.write(f"  RR@10: {results.get('RR@10', 'N/A'):.4f}\n" if results.get('RR@10') else "  RR@10: N/A\n")
            f.write(f"  RR@20: {results.get('RR@20', 'N/A'):.4f}\n" if results.get('RR@20') else "  RR@20: N/A\n")
            f.write(f"  MAP:   {results.get('MAP', 'N/A'):.4f}\n" if results.get('MAP') else "  MAP:   N/A\n")
            f.write("\n")

    print(f"\n💾 Results saved to: experiment_results_multi_dataset.txt")

    # JSON export
    with open('multi_dataset_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'datasets': list(datasets),
            'experiments': len(all_results),
            'extraction_time': datetime.now().isoformat(),
            'log_files': log_files,
            'results': all_results
        }, f, indent=2, ensure_ascii=False)

    print(f"💾 JSON results saved to: multi_dataset_results.json")


def extract_log_file_info(log_file):
    """Extract metadata from a log file path."""
    filename = os.path.basename(log_file)
    mod_time = datetime.fromtimestamp(os.path.getmtime(log_file))
    now = datetime.now()
    time_diff = now - mod_time
    hours_ago = int(time_diff.total_seconds() / 3600)
    
    # Extract service name and datetime from filename
    service_name = "unknown service"
    file_datetime = "unknown time"
    
    # Try ghl_bd_[service]_[date]-[time].log (single or double underscore)
    match = re.match(r'ghl_bd_+([^_]+)_(\d{4}-\d{2}-\d{2})-(\d{2}:\d{2}:\d{2})\.log', filename)
    if match:
        service_name = match.group(1)
        file_date = match.group(2)
        file_time = match.group(3)
        file_datetime = f"{file_date} {file_time}"
    else:
        # Try other patterns, e.g. sabd_spark_2025-09-06-13_59_13.log
        match2 = re.match(r'sabd_spark_(\d{4}-\d{2}-\d{2})-(\d{2}_\d{2}_\d{2})\.log', filename)
        if match2:
            service_name = "spark"
            file_date = match2.group(1)
            file_time = match2.group(2).replace('_', ':')
            file_datetime = f"{file_date} {file_time}"
        else:
            # Try ablation-style filename
            match3 = re.match(r'sabd_spark_ablation_([^_]+)_[^_]+_(\d{4}-\d{2}-\d{2})-(\d{2}_\d{2}_\d{2})\.log', filename)
            if match3:
                service_name = f"spark_ablation_{match3.group(1)}"
                file_date = match3.group(2)
                file_time = match3.group(3).replace('_', ':')
                file_datetime = f"{file_date} {file_time}"
    
    return {
        'filename': filename,
        'service_name': service_name,
        'file_datetime': file_datetime,
        'hours_ago': hours_ago,
        'mod_time': mod_time
    }


def display_log_files_list(log_files):
    """Display log file list (two-column style)."""
    print("\n" + "=" * 80)
    print("📋 Log file list:")
    print("=" * 80)
    print(f"{'Filename':<50} {'Relative time':<15}")
    print("-" * 80)
    
    for log_file in log_files:
        info = extract_log_file_info(log_file)
        print(f"{info['filename']:<50} {info['hours_ago']} hours ago")


def display_log_files_detailed(log_files):
    """Display detailed log file info (service name and file time)."""
    print("\n" + "=" * 100)
    print("📋 Detailed log file info:")
    print("=" * 100)
    print(f"{'Filename':<50} {'Service':<15} {'File time':<20} {'Relative':<15}")
    print("-" * 100)
    
    for log_file in log_files:
        info = extract_log_file_info(log_file)
        print(f"{info['filename']:<50} {info['service_name']:<15} {info['file_datetime']:<20} {info['hours_ago']} hours ago")


def display_detailed_results(results, log_files):
    """Display detailed per-run results."""
    print("\n" + "=" * 80)
    print("📊 Detailed results:")
    print("=" * 80)

    # Group results by dataset
    dataset_groups = {}
    for i, (result, log_file) in enumerate(zip(results, log_files)):
        info = extract_log_file_info(log_file)
        dataset = info['service_name']
        
        if dataset not in dataset_groups:
            dataset_groups[dataset] = []
        dataset_groups[dataset].append((i+1, result, log_file))

    # Print each dataset group
    for dataset, group_results in dataset_groups.items():
        print(f"\n🔹 {dataset.upper()} dataset ({len(group_results)} run(s)):")
        print("-" * 60)
        
        for run_num, result, log_file in group_results:
            filename = os.path.basename(log_file)
            print(f"  Run {run_num} ({filename}):")
            print(f"    RR@1:  {result['RR@1']:.4f}" if result['RR@1'] else "    RR@1:  N/A")
            print(f"    RR@5:  {result['RR@5']:.4f}" if result['RR@5'] else "    RR@5:  N/A")
            print(f"    RR@10: {result['RR@10']:.4f}" if result['RR@10'] else "    RR@10: N/A")
            print(f"    RR@20: {result['RR@20']:.4f}" if result['RR@20'] else "    RR@20: N/A")
            print(f"    MAP:   {result['MAP']:.4f}" if result['MAP'] else "    MAP:   N/A")
            print()


def display_statistics(stats):
    """Print summary statistics table."""
    print("=" * 80)
    print("📈 Statistical analysis:")
    print("=" * 80)
    print(f"{'Metric':<8} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10} {'CV %':<10} {'Count':<8}")
    print("-" * 80)

    for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
        if stats[metric]:
            stat = stats[metric]
            print(
                f"{metric:<8} {stat['mean']:<10.4f} {stat['std']:<10.4f} {stat['min']:<10.4f} {stat['max']:<10.4f} {stat['cv']:<10.2f}% {stat['count']:<8}")
        else:
            print(f"{metric:<8} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<8}")


def display_conclusions(stats):
    """Print qualitative conclusions from CV."""
    print("\n" + "=" * 80)
    print("🎯 Conclusions:")
    print("=" * 80)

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


def save_log_files_info(log_files):
    """Write log file metadata to a text file."""
    with open('log_files_info.txt', 'w', encoding='utf-8') as f:
        f.write("Log file information\n")
        f.write("=" * 100 + "\n")
        f.write(f"Extraction time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of log files: {len(log_files)}\n\n")
        
        f.write("Detailed log file information:\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Filename':<50} {'Service':<15} {'File time':<20} {'Relative':<15}\n")
        f.write("-" * 100 + "\n")
        
        for log_file in log_files:
            info = extract_log_file_info(log_file)
            f.write(f"{info['filename']:<50} {info['service_name']:<15} {info['file_datetime']:<20} {info['hours_ago']} hours ago\n")
    
    print(f"\n💾 Log file info saved to: log_files_info.txt")


def save_analysis_report(results, stats, log_files):
    """Write multi-dataset analysis report to disk."""
    # Infer dataset type(s)
    datasets = set()
    for log_file in log_files:
        info = extract_log_file_info(log_file)
        if 'hadoop' in info['service_name'].lower():
            datasets.add('Hadoop')
        elif 'kibana' in info['service_name'].lower():
            datasets.add('Kibana')
        elif 'spark' in info['service_name'].lower():
            datasets.add('Spark')
    
    dataset_str = ', '.join(sorted(datasets)) if datasets else 'unknown datasets'
    
    with open('multi_dataset_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(f"{dataset_str} dataset experiment analysis report\n")
        f.write("=" * 80 + "\n")
        f.write(f"Analysis time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset(s): {dataset_str}\n")
        f.write(f"Number of runs: {len(results)}\n\n")

        f.write("Detailed results:\n")
        f.write("-" * 40 + "\n")
        for i, result in enumerate(results, 1):
            f.write(f"Run {i}:\n")
            f.write(f"  RR@1:  {result['RR@1']:.4f}\n" if result['RR@1'] else "  RR@1:  N/A\n")
            f.write(f"  RR@5:  {result['RR@5']:.4f}\n" if result['RR@5'] else "  RR@5:  N/A\n")
            f.write(f"  RR@10: {result['RR@10']:.4f}\n" if result['RR@10'] else "  RR@10: N/A\n")
            f.write(f"  RR@20: {result['RR@20']:.4f}\n" if result['RR@20'] else "  RR@20: N/A\n")
            f.write(f"  MAP:   {result['MAP']:.4f}\n" if result['MAP'] else "  MAP:   N/A\n")
            f.write("\n")

        f.write("Statistical analysis:\n")
        f.write("-" * 40 + "\n")
        for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
            if stats[metric]:
                stat = stats[metric]
                f.write(f"{metric}: {stat['mean']:.4f} ± {stat['std']:.4f} (CV={stat['cv']:.2f}%)\n")
            else:
                f.write(f"{metric}: Data unavailable\n")

    print(f"\n💾 Analysis report saved to: multi_dataset_analysis_report.txt")


def process_dataset(dataset_name, log_files, dataset_results):
    """Process one dataset group."""
    print(f"\n🔹 Processing {dataset_name.upper()} dataset...")
    print("=" * 60)
    
    if not dataset_results:
        print(f"❌ No usable results for {dataset_name} dataset")
        return
    
    # Compute statistics
    stats = calculate_statistics(dataset_results)
    
    # Detailed per-run output
    print(f"\n📊 {dataset_name.upper()} dataset detailed results:")
    print("-" * 50)
    for i, result in enumerate(dataset_results, 1):
        print(f"Run {i}:")
        print(f"  RR@1:  {result['RR@1']:.4f}" if result['RR@1'] else "  RR@1:  N/A")
        print(f"  RR@5:  {result['RR@5']:.4f}" if result['RR@5'] else "  RR@5:  N/A")
        print(f"  RR@10: {result['RR@10']:.4f}" if result['RR@10'] else "  RR@10: N/A")
        print(f"  RR@20: {result['RR@20']:.4f}" if result['RR@20'] else "  RR@20: N/A")
        print(f"  MAP:   {result['MAP']:.4f}" if result['MAP'] else "  MAP:   N/A")
        print()
    
    # Summary statistics
    print(f"📈 {dataset_name.upper()} dataset statistical analysis:")
    print("-" * 50)
    for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
        if stats[metric]:
            stat = stats[metric]
            print(f"{metric}: {stat['mean']:.4f} ± {stat['std']:.4f} (CV={stat['cv']:.2f}%)")
        else:
            print(f"{metric}: Data unavailable")
    
    # Persist outputs
    save_dataset_results(dataset_name, dataset_results, log_files, stats)
    
    return stats


def save_dataset_results(dataset_name, results, log_files, stats):
    """Save per-dataset text, JSON, and report files."""
    # Plain-text summary
    txt_filename = f'ghl_bd_result_{dataset_name.lower()}.txt'
    with open(txt_filename, 'w', encoding='utf-8') as f:
        f.write(f"GHL_BD {dataset_name.upper()} dataset experiment results\n")
        f.write("=" * 70 + "\n")
        f.write(f"Extraction time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset: {dataset_name.upper()}\n")
        f.write(f"Number of log files: {len(log_files)}\n")
        f.write(f"Successfully extracted: {len(results)} run(s)\n\n")

        for i, result in enumerate(results, 1):
            f.write(f"Run {i}:\n")
            f.write(f"  RR@1:  {result['RR@1']:.4f}\n" if result['RR@1'] else "  RR@1:  N/A\n")
            f.write(f"  RR@5:  {result['RR@5']:.4f}\n" if result['RR@5'] else "  RR@5:  N/A\n")
            f.write(f"  RR@10: {result['RR@10']:.4f}\n" if result['RR@10'] else "  RR@10: N/A\n")
            f.write(f"  RR@20: {result['RR@20']:.4f}\n" if result['RR@20'] else "  RR@20: N/A\n")
            f.write(f"  MAP:   {result['MAP']:.4f}\n" if result['MAP'] else "  MAP:   N/A\n")
            f.write("\n")

    print(f"💾 {dataset_name.upper()} results saved to: {txt_filename}")

    # JSON export
    json_filename = f'ghl_bd_result_{dataset_name.lower()}.json'
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump({
            'dataset': dataset_name.upper(),
            'experiments': len(results),
            'extraction_time': datetime.now().isoformat(),
            'log_files': log_files,
            'results': results,
            'statistics': stats
        }, f, indent=2, ensure_ascii=False)

    print(f"💾 {dataset_name.upper()} JSON results saved to: {json_filename}")
    
    # Per-dataset analysis report
    report_filename = f'ghl_bd_analysis_report_{dataset_name.lower()}.txt'
    with open(report_filename, 'w', encoding='utf-8') as f:
        f.write(f"GHL_BD {dataset_name.upper()} dataset experiment analysis report\n")
        f.write("=" * 80 + "\n")
        f.write(f"Analysis time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset: {dataset_name.upper()}\n")
        f.write(f"Number of runs: {len(results)}\n\n")

        f.write("Detailed results:\n")
        f.write("-" * 40 + "\n")
        for i, result in enumerate(results, 1):
            f.write(f"Run {i}:\n")
            f.write(f"  RR@1:  {result['RR@1']:.4f}\n" if result['RR@1'] else "  RR@1:  N/A\n")
            f.write(f"  RR@5:  {result['RR@5']:.4f}\n" if result['RR@5'] else "  RR@5:  N/A\n")
            f.write(f"  RR@10: {result['RR@10']:.4f}\n" if result['RR@10'] else "  RR@10: N/A\n")
            f.write(f"  RR@20: {result['RR@20']:.4f}\n" if result['RR@20'] else "  RR@20: N/A\n")
            f.write(f"  MAP:   {result['MAP']:.4f}\n" if result['MAP'] else "  MAP:   N/A\n")
            f.write("\n")

        f.write("Statistical analysis:\n")
        f.write("-" * 40 + "\n")
        for metric in ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'MAP']:
            if stats[metric]:
                stat = stats[metric]
                f.write(f"{metric}: {stat['mean']:.4f} ± {stat['std']:.4f} (CV={stat['cv']:.2f}%)\n")
            else:
                f.write(f"{metric}: Data unavailable\n")

    print(f"💾 {dataset_name.upper()} analysis report saved to: {report_filename}")


def main():
    print("🚀 Auto-extracting and analyzing experiment results for three datasets...")
    print("=" * 80)

    # Step 1: collect recent log files
    print("📊 Step 1: Get recent log files...")
    recent_logs = get_recent_logs(15)  # most recent 15

    if not recent_logs:
        print("❌ No log files found")
        return

    # Step 1.5: list log files
    print("\n📊 Step 1.5: Display log file list...")
    display_log_files_list(recent_logs)
    
    # Step 1.6: detailed log file info
    print("\n📊 Step 1.6: Display detailed log file info...")
    display_log_files_detailed(recent_logs)
    
    # Step 1.7: save log file metadata
    print("\n📊 Step 1.7: Save log file information...")
    save_log_files_info(recent_logs)

    # Step 2: parse metrics from logs
    print("\n📊 Step 2: Extract experiment results...")
    all_results = extract_all_results(recent_logs)
    
    if not all_results:
        print("❌ Failed to extract any results")
        return

    # Step 3: group by dataset
    print("\n📊 Step 3: Group by dataset...")
    dataset_groups = {}
    for i, (result, log_file) in enumerate(zip(all_results, recent_logs)):
        info = extract_log_file_info(log_file)
        dataset = info['service_name']
        
        # Normalize dataset name
        if 'hadoop' in dataset.lower():
            dataset = 'hadoop'
        elif 'kibana' in dataset.lower():
            dataset = 'kibana'
        elif 'spark' in dataset.lower():
            dataset = 'spark'
        else:
            dataset = 'unknown'
        
        if dataset not in dataset_groups:
            dataset_groups[dataset] = {'results': [], 'log_files': []}
        dataset_groups[dataset]['results'].append(result)
        dataset_groups[dataset]['log_files'].append(log_file)

    print(f"🔍 Discovered dataset(s): {', '.join(dataset_groups.keys())}")

    # Step 4: process each dataset
    print("\n📊 Step 4: Process each dataset...")
    all_stats = {}
    for dataset_name, data in dataset_groups.items():
        if dataset_name != 'unknown':
            stats = process_dataset(dataset_name, data['log_files'], data['results'])
            all_stats[dataset_name] = stats

    print("\n✅ Analysis complete. Generated files:")
    print("  - log_files_info.txt (log file metadata)")
    for dataset_name in dataset_groups.keys():
        if dataset_name != 'unknown':
            print(f"  - ghl_bd_result_{dataset_name}.txt ({dataset_name.upper()} results)")
            print(f"  - ghl_bd_result_{dataset_name}.json ({dataset_name.upper()} JSON)")
            print(f"  - ghl_bd_analysis_report_{dataset_name}.txt ({dataset_name.upper()} analysis report)")

    print("\n📖 View outputs:")
    print("  cat log_files_info.txt")
    for dataset_name in dataset_groups.keys():
        if dataset_name != 'unknown':
            print(f"  cat ghl_bd_result_{dataset_name}.txt")
            print(f"  cat ghl_bd_analysis_report_{dataset_name}.txt")


if __name__ == "__main__":
    main()
