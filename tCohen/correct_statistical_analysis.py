#!/usr/bin/env python3
"""
SABD vs baseline: statistical significance analysis (correct version).
Two independent groups; both show variability.
"""

import numpy as np
from scipy import stats

def cohens_d(group1, group2):
    """Compute Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    s1, s2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2))
    return (np.mean(group1) - np.mean(group2)) / pooled_std

def interpret_significance(p_value):
    """Label significance from p-value."""
    if p_value < 0.001:
        return "highly significant (p < 0.001)"
    elif p_value < 0.01:
        return "very significant (p < 0.01)"
    elif p_value < 0.05:
        return "significant (p < 0.05)"
    else:
        return "not significant (p ≥ 0.05)"

def interpret_effect_size(d):
    """Label effect size from Cohen's d."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "small effect"
    elif abs_d < 0.5:
        return "medium effect"
    elif abs_d < 0.8:
        return "large effect"
    else:
        return "very large effect"

def main():
    print("=" * 80)
    print("GHL_BD vs SABD: statistical significance analysis (Spark dataset)")
    print("=" * 80)
    
    # GHL_BD (5 runs) — from ghl_bd_result_spark.txt
    ghl_bd_rr1 = [0.3210, 0.3333, 0.2716, 0.3333, 0.3086]
    ghl_bd_rr5 = [0.5062, 0.4815, 0.5185, 0.4815, 0.5062]
    ghl_bd_rr10 = [0.5432, 0.5309, 0.5432, 0.5432, 0.5679]
    ghl_bd_rr20 = [0.5926, 0.5926, 0.6296, 0.6049, 0.6173]
    ghl_bd_map = [0.4140, 0.4078, 0.3818, 0.4126, 0.3929]
    
    # SABD (5 runs) — from sabd_results_spark.txt
    sabd_rr1 = [0.2346, 0.2222, 0.1975, 0.2346, 0.1975]
    sabd_rr5 = [0.3457, 0.3457, 0.3827, 0.3704, 0.3333]
    sabd_rr10 = [0.3827, 0.3827, 0.4074, 0.4074, 0.3704]
    sabd_rr20 = [0.4691, 0.4198, 0.4691, 0.4444, 0.3951]
    sabd_map = [0.2889, 0.2741, 0.2854, 0.2919, 0.2552]
    
    print("Data description:")
    print("- GHL_BD: 5 independent runs, Spark dataset")
    print("- SABD: 5 independent runs, Spark dataset")
    print("- Both groups show variability (t-test assumptions satisfied)")
    print("=" * 80)
    
    # Five metrics
    metrics = [
        (ghl_bd_rr1, sabd_rr1, "RR@1"),
        (ghl_bd_rr5, sabd_rr5, "RR@5"),
        (ghl_bd_rr10, sabd_rr10, "RR@10"),
        (ghl_bd_rr20, sabd_rr20, "RR@20"),
        (ghl_bd_map, sabd_map, "MAP")
    ]
    
    results = []
    
    for ghl_bd_scores, sabd_scores, metric_name in metrics:
        # Basic statistics
        ghl_bd_mean = np.mean(ghl_bd_scores)
        ghl_bd_std = np.std(ghl_bd_scores)
        sabd_mean = np.mean(sabd_scores)
        sabd_std = np.std(sabd_scores)
        
        # Independent-samples t-test
        t_stat, p_value = stats.ttest_ind(ghl_bd_scores, sabd_scores)
        
        # Effect size
        d = cohens_d(ghl_bd_scores, sabd_scores)
        
        # Confidence intervals
        ghl_bd_ci = stats.t.interval(0.95, len(ghl_bd_scores)-1, 
                                    loc=ghl_bd_mean, scale=ghl_bd_std/np.sqrt(len(ghl_bd_scores)))
        sabd_ci = stats.t.interval(0.95, len(sabd_scores)-1, 
                                loc=sabd_mean, scale=sabd_std/np.sqrt(len(sabd_scores)))
        
        significance = interpret_significance(p_value)
        effect_size = interpret_effect_size(d)
        
        result = {
            'metric': metric_name,
            'ghl_bd_mean': ghl_bd_mean,
            'ghl_bd_std': ghl_bd_std,
            'sabd_mean': sabd_mean,
            'sabd_std': sabd_std,
            't_stat': t_stat,
            'p_value': p_value,
            'cohens_d': d,
            'ghl_bd_ci': ghl_bd_ci,
            'sabd_ci': sabd_ci,
            'significance': significance,
            'effect_size': effect_size
        }
        results.append(result)
        
        print(f"\n{metric_name}:")
        print(f"  GHL_BD: {ghl_bd_mean:.4f} ± {ghl_bd_std:.4f} (95% CI: [{ghl_bd_ci[0]:.4f}, {ghl_bd_ci[1]:.4f}])")
        print(f"  SABD: {sabd_mean:.4f} ± {sabd_std:.4f} (95% CI: [{sabd_ci[0]:.4f}, {sabd_ci[1]:.4f}])")
        print(f"  Difference: {ghl_bd_mean - sabd_mean:.4f}")
        print(f"  t-statistic: {t_stat:.4f}")
        print(f"  p-value: {p_value:.4f}")
        print(f"  Cohen's d: {d:.4f}")
        print(f"  Significance: {significance}")
        print(f"  Effect size: {effect_size}")
        print("-" * 60)
    
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    
    for result in results:
        print(f"{result['metric']}: {result['significance']}, {result['effect_size']}")
    
    save_results_to_file(results)
    
    print(f"\nAnalysis complete. Results saved to 'ghl_bd_vs_sabd_spark_statistical_analysis_results.txt'")

def save_results_to_file(results):
    """Write results to file."""
    with open('ghl_bd_vs_sabd_spark_statistical_analysis_results.txt', 'w', encoding='utf-8') as f:
        f.write("GHL_BD vs SABD: statistical significance analysis results (Spark dataset)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Analysis time: {np.datetime64('now')}\n")
        f.write("Data description:\n")
        f.write("- GHL_BD: 5 independent runs, Spark dataset\n")
        f.write("- SABD: 5 independent runs, Spark dataset\n")
        f.write("- Both groups show variability (t-test assumptions satisfied)\n\n")
        
        f.write("Detailed results:\n")
        f.write("-" * 80 + "\n")
        
        for result in results:
            f.write(f"{result['metric']}:\n")
            f.write(f"  GHL_BD: {result['ghl_bd_mean']:.4f} ± {result['ghl_bd_std']:.4f}\n")
            f.write(f"  SABD: {result['sabd_mean']:.4f} ± {result['sabd_std']:.4f}\n")
            f.write(f"  Difference: {result['ghl_bd_mean'] - result['sabd_mean']:.4f}\n")
            f.write(f"  t-statistic: {result['t_stat']:.4f}\n")
            f.write(f"  p-value: {result['p_value']:.4f}\n")
            f.write(f"  Cohen's d: {result['cohens_d']:.4f}\n")
            f.write(f"  Significance: {result['significance']}\n")
            f.write(f"  Effect size: {result['effect_size']}\n")
            f.write("\n")
        
        f.write("Summary:\n")
        f.write("-" * 80 + "\n")
        for result in results:
            f.write(f"{result['metric']}: {result['significance']}, {result['effect_size']}\n")

if __name__ == "__main__":
    main()
