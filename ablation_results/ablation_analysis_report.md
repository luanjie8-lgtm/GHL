# Ablation experiment results report

Generated: 2025-09-22 14:35:03

## Overview

This report summarizes six ablation runs:

- **baseline**: Baseline — no LLM fusion, no graph, no hard mining
- **llm_only**: LLM fusion only — LLM reranking enabled
- **graph_only**: Graph + GNN only — graph neural network enabled
- **mining_only**: Hard hierarchical mining only — hard negative mining enabled
- **llm_mining**: LLM reranking + hard hierarchical mining
- **full_model**: Full model — all components enabled

## Performance

### Main metrics

| ablation_name   |     RR@1 |     RR@5 |    RR@10 |    RR@20 |      map |
|:----------------|---------:|---------:|---------:|---------:|---------:|
| mining_only     | 0.197531 | 0.345679 | 0.419753 | 0.432099 | 0.2656   |
| graph_only      | 0.209877 | 0.333333 | 0.345679 | 0.395062 | 0.256538 |
| llm_only        | 0.345679 | 0.493827 | 0.530864 | 0.580247 | 0.416824 |
| full_model      | 0.308642 | 0.506173 | 0.567901 | 0.617284 | 0.392856 |
| llm_mining      | 0.333333 | 0.469136 | 0.555556 | 0.617284 | 0.40758  |
| baseline        | 0.185185 | 0.333333 | 0.37037  | 0.382716 | 0.247763 |

### Best per metric

- **RR@1**: llm_only (0.3457)
- **RR@5**: full_model (0.5062)
- **RR@10**: full_model (0.5679)
- **RR@20**: full_model (0.6173)
- **map**: llm_only (0.4168)

### Component contribution

Improvement vs. baseline:

#### mining_only
- RR@1: +6.67%
- RR@5: +3.70%
- RR@10: +13.33%
- RR@20: +12.90%
- map: +7.20%

#### graph_only
- RR@1: +13.33%
- RR@5: +0.00%
- RR@10: -6.67%
- RR@20: +3.23%
- map: +3.54%

#### llm_only
- RR@1: +86.67%
- RR@5: +48.15%
- RR@10: +43.33%
- RR@20: +51.61%
- map: +68.24%

#### full_model
- RR@1: +66.67%
- RR@5: +51.85%
- RR@10: +53.33%
- RR@20: +61.29%
- map: +58.56%

#### llm_mining
- RR@1: +80.00%
- RR@5: +40.74%
- RR@10: +50.00%
- RR@20: +61.29%
- map: +64.50%

## Conclusions

From the experiments:

1. How much each component contributes
2. Synergy between components
3. Recommended configuration
