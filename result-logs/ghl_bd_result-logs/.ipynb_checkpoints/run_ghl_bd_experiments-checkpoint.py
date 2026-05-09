#!/usr/bin/env python3
"""
Run GHL-BD experiments on three datasets with five random seeds each.
Hadoop is listed first.
"""
import subprocess
import sys
import time
from datetime import datetime

def run_experiment(config_file, seed):
    """Run a single experiment."""
    dataset_name = config_file.split('_')[-1].split('.')[0]  # dataset name from config filename
    print(f"\n{'='*70}")
    print(f"🚀 Starting GHL-BD {dataset_name.upper()} experiment — random seed: {seed}")
    print(f"⏰ Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Config file: {config_file}")
    print(f"{'='*70}")
    
    try:
        # Run experiment
        cmd = [
            "python", "experiments/sabd.py", 
            "with", f"json_parameters/{config_file}", 
            f"seed={seed}"
        ]
        
        print(f"Command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)  # 2-hour timeout
        
        if result.returncode == 0:
            print(f"✅ {dataset_name.upper()} seed {seed} experiment finished")
            print(f"⏰ End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            return True
        else:
            print(f"❌ {dataset_name.upper()} seed {seed} experiment failed")
            print(f"stderr: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {dataset_name.upper()} seed {seed} experiment timed out (2 hours)")
        return False
    except Exception as e:
        print(f"❌ {dataset_name.upper()} seed {seed} experiment error: {e}")
        return False

def main():
    print("🚀 Starting GHL-BD multi-dataset experiments (5 random seeds per dataset)")
    print("=" * 80)
    
    # Config files and random seeds
    configs = [
        'ghl_bd_hadoop.json',    # Hadoop first
        'ghl_bd_spark.json',
        'ghl_bd_kibana.json'
    ]
    
    seeds = [731545907, 42, 123, 456, 789]
    
    total_experiments = len(configs) * len(seeds)
    current_experiment = 0
    successful_runs = 0
    failed_runs = 0
    
    # Run each dataset in order
    for config_file in configs:
        dataset_name = config_file.split('_')[-1].split('.')[0]
        print(f"\n{'='*80}")
        print(f"📊 Starting {dataset_name.upper()} dataset")
        print(f"{'='*80}")
        
        dataset_success = 0
        dataset_failed = 0
        
        for seed in seeds:
            current_experiment += 1
            print(f"\n📊 Overall progress: {current_experiment}/{total_experiments}")
            print(f"📊 {dataset_name.upper()} progress: {dataset_success + dataset_failed + 1}/{len(seeds)}")
            
            success = run_experiment(config_file, seed)
            
            if success:
                successful_runs += 1
                dataset_success += 1
            else:
                failed_runs += 1
                dataset_failed += 1
            
            # Short pause between experiments
            if current_experiment < total_experiments:
                print(f"\n⏳ Waiting 10 seconds before the next experiment...")
                time.sleep(10)
        
        print(f"\n📊 {dataset_name.upper()} dataset finished:")
        print(f"   Succeeded: {dataset_success}/{len(seeds)}")
        print(f"   Failed: {dataset_failed}/{len(seeds)}")
    
    # Summary
    print(f"\n{'='*80}")
    print(f"🎯 All experiments finished — summary:")
    print(f"   Total runs: {total_experiments}")
    print(f"   Succeeded: {successful_runs}/{total_experiments}")
    print(f"   Failed: {failed_runs}/{total_experiments}")
    print(f"   Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")
    
    if successful_runs > 0:
        print(f"\n📁 View results (Hadoop first):")
        print(f"   ls result-logs/sabd_hadoop_*.log")
        print(f"   ls result-logs/sabd_spark_*.log") 
        print(f"   ls result-logs/sabd_kibana_*.log")
        print(f"   python tCohen/complete_analysis.py")

if __name__ == "__main__":
    main()
