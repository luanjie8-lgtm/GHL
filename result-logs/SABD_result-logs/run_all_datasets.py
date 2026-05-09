#!/usr/bin/env python3
"""
Batch-run SABD experiments on three datasets.
Order: hadoop -> spark -> kibana.
Five random seeds per dataset: [731545907, 42, 123, 456, 789]
"""

import subprocess
import sys
import os
import time
from datetime import datetime

def run_experiment(config_file, seed, dataset_name, run_id):
    """Run a single experiment."""
    print(f"\n{'='*80}")
    print(f"🚀 Starting {dataset_name} — seed {seed} (run {run_id}/5)")
    print(f"⏰ Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")
    
    # Command line — Sacred-style invocation
    cmd = [
        "python", "experiments/sabd.py",
        "with", config_file,
        "seed=" + str(seed)
    ]
    
    print(f"📝 Command: {' '.join(cmd)}")
    
    try:
        start_time = time.time()
        result = subprocess.run(cmd, check=True, capture_output=False)
        end_time = time.time()
        
        duration = end_time - start_time
        print(f"✅ {dataset_name} — seed {seed} finished in {duration:.2f} s")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ {dataset_name} — seed {seed} failed (exit code {e.returncode})")
        return False
    except Exception as e:
        print(f"❌ {dataset_name} — seed {seed} error: {str(e)}")
        return False

def main():
    """Entry point."""
    print("🎯 SABD batch experiments starting")
    print(f"⏰ Overall start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Config paths and dataset names
    datasets = [
        ("json_parameters/sabd_hadoop.json", "hadoop"),
        ("json_parameters/sabd_spark.json", "spark"), 
        ("json_parameters/sabd_kibana.json", "kibana")
    ]
    
    seeds = [731545907, 42, 123, 456, 789]
    
    total_experiments = len(datasets) * len(seeds)
    completed = 0
    failed = 0
    
    overall_start_time = time.time()
    
    # Run datasets in order
    for config_file, dataset_name in datasets:
        print(f"\n{'#'*80}")
        print(f"📊 Dataset: {dataset_name.upper()}")
        print(f"{'#'*80}")
        
        if not os.path.exists(config_file):
            print(f"❌ Config file not found: {config_file}")
            failed += len(seeds)
            continue
        
        for i, seed in enumerate(seeds, 1):
            success = run_experiment(config_file, seed, dataset_name, i)
            
            if success:
                completed += 1
            else:
                failed += 1
            
            progress = (completed + failed) / total_experiments * 100
            print(f"📈 Overall progress: {progress:.1f}% ({completed + failed}/{total_experiments})")
            
            if i < len(seeds):
                print("⏳ Waiting 5 seconds before the next seed...")
                time.sleep(5)
        
        print(f"✅ {dataset_name.upper()} dataset finished.")
        
        if dataset_name != "kibana":
            print("⏳ Waiting 10 seconds before the next dataset...")
            time.sleep(10)
    
    overall_end_time = time.time()
    total_duration = overall_end_time - overall_start_time
    
    print(f"\n{'='*80}")
    print("🎉 All experiments finished.")
    print(f"{'='*80}")
    print(f"⏰ Overall end: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⏱️  Total time: {total_duration:.2f} s ({total_duration/60:.2f} min)")
    print(f"📊 Succeeded: {completed}/{total_experiments}")
    print(f"❌ Failed: {failed}/{total_experiments}")
    print(f"✅ Success rate: {completed/total_experiments*100:.1f}%")
    
    if failed > 0:
        print(f"\n⚠️  {failed} run(s) failed — check log files")
    else:
        print(f"\n🎯 All runs completed successfully.")
    
    print(f"\n📁 Output locations:")
    print(f"  - Logs: result-logs/")
    print(f"  - Experiment configs: experiments/")
    print(f"  - Statistics: tCohen/")

if __name__ == "__main__":
    main()
