# Ablation experiment results report

Generated: 2025-09-22 13:58:36

## Overview

This report summarizes eight ablation runs:

- **baseline**: Baseline — no LLM fusion, no graph, no hard mining
- **llm_only**: LLM fusion only — LLM reranking enabled
- **graph_only**: Graph + GNN only — graph neural network enabled
- **mining_only**: Hard hierarchical mining only — hard negative mining enabled (tuned)
- **llm_graph**: LLM reranking + graph structure
- **graph_mining**: Graph structure + hard hierarchical mining
- **llm_mining**: LLM reranking + hard hierarchical mining
- **full_model**: Full model — all components enabled

## Performance

### Main metrics

| ablation_name    |     RR@1 |     RR@5 |    RR@10 |    RR@20 |      map |
|:-----------------|---------:|---------:|---------:|---------:|---------:|
| 2025-09-20-17_39 | 0.308642 | 0.506173 | 0.567901 | 0.617284 | 0.392856 |
| 2025-09-20-18_10 | 0.333333 | 0.481481 | 0.54321  | 0.604938 | 0.412554 |
| 2025-09-20-18_39 | 0.271605 | 0.518519 | 0.54321  | 0.62963  | 0.381768 |
| 2025-09-20-19_08 | 0.333333 | 0.481481 | 0.530864 | 0.592593 | 0.407791 |
| 2025-09-20-19_40 | 0.320988 | 0.506173 | 0.54321  | 0.592593 | 0.414041 |

### Best per metric

- **RR@1**: 2025-09-20-18_10 (0.3333)
- **RR@5**: 2025-09-20-18_39 (0.5185)
- **RR@10**: 2025-09-20-17_39 (0.5679)
- **RR@20**: 2025-09-20-18_39 (0.6296)
- **map**: 2025-09-20-19_40 (0.4140)

### Component contribution

## Conclusions

From the experiments:

1. How much each component contributes
2. Synergy between components
3. Recommended configuration
