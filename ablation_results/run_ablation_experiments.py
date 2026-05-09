#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ablation experiment runner.
Runs multiple ablation configs and collects results.
"""

import os
import sys
import json
import subprocess
import time
import logging
from datetime import datetime
from pathlib import Path

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ablation_experiments.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class AblationExperimentRunner:
    def __init__(self, base_dir="."):
        self.base_dir = Path(base_dir)
        self.experiments_dir = self.base_dir / "experiments"
        self.configs_dir = self.base_dir / "json_parameters"
        self.results_dir = self.base_dir / "ablation_results"
        self.results_dir.mkdir(exist_ok=True)
        
        # Ablation experiment config list
        self.ablation_configs = [
            {
                "name": "baseline",
                "config_file": "ghl_bd_spark_ablation_baseline.json",
                "description": "Baseline — no LLM fusion, no graph, no hard mining"
            },
            {
                "name": "llm_only", 
                "config_file": "ghl_bd_spark_ablation_llm_only.json",
                "description": "LLM fusion only — LLM reranking enabled"
            },
            {
                "name": "graph_only",
                "config_file": "ghl_bd_spark_ablation_graph_only.json", 
                "description": "Graph + GNN only — graph neural network enabled"
            },
            {
                "name": "mining_only",
                "config_file": "ghl_bd_spark_ablation_mining_only.json",
                "description": "Hard hierarchical mining only — hard negative mining enabled"
            },
            {
                "name": "llm_graph",
                "config_file": "ghl_bd_spark_ablation_llm_graph.json",
                "description": "LLM reranking + graph structure"
            },
            {
                "name": "graph_mining",
                "config_file": "ghl_bd_spark_ablation_graph_mining.json",
                "description": "Graph structure + hard hierarchical mining"
            },
            {
                "name": "llm_mining",
                "config_file": "ghl_bd_spark_ablation_llm_mining.json",
                "description": "LLM reranking + hard hierarchical mining"
            },
            {
                "name": "full_model",
                "config_file": "ghl_bd_spark_ablation_full.json",
                "description": "Full model — all components enabled"
            }
        ]
        
        # In-memory experiment results
        self.experiment_results = {}
        
    def validate_configs(self):
        """Check that all JSON config files exist."""
        logger.info("Validating config files...")
        missing_configs = []
        
        for config in self.ablation_configs:
            config_path = self.configs_dir / config["config_file"]
            if not config_path.exists():
                missing_configs.append(config["config_file"])
            else:
                logger.info(f"✓ Found config file: {config['config_file']}")
                
        if missing_configs:
            logger.error(f"Missing config files: {missing_configs}")
            return False
        return True
    
    def run_single_experiment(self, config_info, seed=None):
        """Run one ablation experiment."""
        config_name = config_info["name"]
        config_file = config_info["config_file"]
        description = config_info["description"]
        
        logger.info(f"Starting experiment: {config_name}")
        logger.info(f"Description: {description}")
        logger.info(f"Config file: {config_file}")
        
        # Build sacred command
        cmd = [
            "python", str(self.experiments_dir / "sabd.py"),
            "with", str(self.configs_dir / config_file),
            "--file_storage", str(self.experiments_dir)
        ]
        
        # Append random seed if given
        if seed is not None:
            cmd.extend([f"seed={seed}"])
        
        # Append database_name for log naming
        cmd.extend([f"database_name=ghl_bd_spark_ablation_{config_name}"])
        
        logger.info(f"Running command: {' '.join(cmd)}")
        
        try:
            # Record start time
            start_time = datetime.now()
            
            # Run experiment
            result = subprocess.run(
                cmd,
                cwd=self.base_dir,
                capture_output=True,
                text=True,
                timeout=7200  # 2-hour timeout
            )
            
            # Record end time
            end_time = datetime.now()
            duration = end_time - start_time
            
            # Build result record
            experiment_result = {
                "config_name": config_name,
                "config_file": config_file,
                "description": description,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "duration_seconds": duration.total_seconds(),
                "return_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "success": result.returncode == 0
            }
            
            # Write per-config JSON
            result_file = self.results_dir / f"{config_name}_result.json"
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(experiment_result, f, indent=2, ensure_ascii=False)
            
            if result.returncode == 0:
                logger.info(f"✓ Experiment {config_name} finished successfully in {duration}")
            else:
                logger.error(f"✗ Experiment {config_name} failed, return code: {result.returncode}")
                logger.error(f"Stderr: {result.stderr}")
            
            return experiment_result
            
        except subprocess.TimeoutExpired:
            logger.error(f"✗ Experiment {config_name} timed out")
            return {
                "config_name": config_name,
                "success": False,
                "error": "timeout"
            }
        except Exception as e:
            logger.error(f"✗ Experiment {config_name} raised: {str(e)}")
            return {
                "config_name": config_name,
                "success": False,
                "error": str(e)
            }
    
    def run_all_experiments(self, seeds=None):
        """Run all ablation experiments in sequence."""
        if not self.validate_configs():
            logger.error("Config validation failed; exiting")
            return
        
        logger.info("Starting ablation experiments...")
        
        # Default seed if none provided
        if seeds is None:
            seeds = [731545907]  # same as baseline JSON default
        
        all_results = []
        
        for seed in seeds:
            logger.info(f"Using random seed: {seed}")
            
            for config_info in self.ablation_configs:
                result = self.run_single_experiment(config_info, seed)
                all_results.append(result)
                
                # Pause between runs to reduce resource contention
                time.sleep(30)
        
        # Write summary JSON
        summary_file = self.results_dir / f"ablation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        self.print_summary(all_results)
        
        return all_results
    
    def print_summary(self, results):
        """Log a short summary of run outcomes."""
        logger.info("=" * 60)
        logger.info("Ablation experiment summary")
        logger.info("=" * 60)
        
        successful = [r for r in results if r.get("success", False)]
        failed = [r for r in results if not r.get("success", False)]
        
        logger.info(f"Total runs: {len(results)}")
        logger.info(f"Succeeded: {len(successful)}")
        logger.info(f"Failed: {len(failed)}")
        
        if successful:
            logger.info("\nSuccessful:")
            for result in successful:
                duration = result.get("duration_seconds", 0)
                logger.info(f"  ✓ {result['config_name']}: {duration:.1f}s")
        
        if failed:
            logger.info("\nFailed:")
            for result in failed:
                error = result.get("error", "unknown")
                logger.info(f"  ✗ {result['config_name']}: {error}")
        
        logger.info("=" * 60)

def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run ablation experiments")
    parser.add_argument("--seeds", nargs="+", type=int, 
                       help="Random seeds, e.g. --seeds 123 456 789")
    parser.add_argument("--config", type=str,
                       help="Run only this config name")
    parser.add_argument("--base-dir", type=str, default=".",
                       help="Project root directory")
    
    args = parser.parse_args()
    
    runner = AblationExperimentRunner(args.base_dir)
    
    if args.config:
        # Single named config
        config_info = next((c for c in runner.ablation_configs if c["name"] == args.config), None)
        if config_info:
            seed = args.seeds[0] if args.seeds else 731545907
            runner.run_single_experiment(config_info, seed)
        else:
            logger.error(f"Unknown config: {args.config}")
    else:
        # All configs
        runner.run_all_experiments(args.seeds)

if __name__ == "__main__":
    main()
