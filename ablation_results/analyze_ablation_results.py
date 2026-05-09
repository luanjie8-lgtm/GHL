#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ablation experiment analysis script.
Compares ablation runs and generates reports.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import logging

# Matplotlib fonts (CJK + Latin fallback)
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AblationResultAnalyzer:
    def __init__(self, results_dir="ablation_results", selected_configs=None):
        self.results_dir = Path(results_dir)
        self.experiment_data = {}
        self.metrics_data = []
        self.selected_configs = set(selected_configs) if selected_configs else None
        
    def load_experiment_results(self):
        """Load experiment results from JSON files."""
        logger.info("Loading experiment results...")
        
        # Find all *_result.json files
        result_files = list(self.results_dir.glob("*_result.json"))
        
        for result_file in result_files:
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                config_name = data.get('config_name', 'unknown')
                self.experiment_data[config_name] = data
                
                logger.info(f"Loaded experiment: {config_name}")
                
            except Exception as e:
                logger.error(f"Failed to load file {result_file}: {e}")
        
        # If none found, try ablation summary JSON files
        if not result_files:
            summary_files = list(self.results_dir.glob("ablation_summary_*.json"))
            for summary_file in summary_files:
                try:
                    with open(summary_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    if isinstance(data, list):
                        for experiment in data:
                            config_name = experiment.get('config_name', 'unknown')
                            self.experiment_data[config_name] = experiment
                            logger.info(f"Loaded experiment from summary: {config_name}")
                    
                except Exception as e:
                    logger.error(f"Failed to load summary file {summary_file}: {e}")
    
    def extract_metrics_from_logs(self):
        """Extract metrics from log files under result-logs."""
        logger.info("Extracting metrics from logs...")
        
        log_dir = Path("result-logs")
        if not log_dir.exists():
            logger.warning("Log directory does not exist")
            return
        
        # Only standard six ablation logs from result-logs root; ignore the rest
        valid_names = {
            'baseline','llm_only','graph_only','mining_only','llm_mining','full_model'
        }
        selected_logs = []
        for name in valid_names:
            # Match common log names (ablation + config name)
            matched = list(log_dir.glob(f"ghl_bd*ablation*{name}*.log"))
            # Root directory only (no subfolders)
            matched = [p for p in matched if p.parent == log_dir]
            if matched:
                # Keep all logs per config; aggregate later if duplicated
                for p in matched:
                    selected_logs.append((p, name))
        logger.info(f"Matched {len(selected_logs)} ablation log(s) in root directory")
        for p, name in selected_logs:
            logger.info(f"  - {p.name} -> {name}")

        # Parse and collect metrics
        for log_file, ablation_name in selected_logs:
            try:
                metrics = self.parse_log_file(log_file)
                if metrics:
                    metrics['ablation_name'] = ablation_name
                    self.metrics_data.append(metrics)
                    logger.info(f"Extracted metrics: {ablation_name}")
            except Exception as e:
                logger.error(f"Failed to parse log file {log_file}: {e}")

    def _infer_ablation_name(self, log_file: Path) -> str:
        """Infer ablation name from log content or filename (underscore-safe)."""
        # 1) Prefer in-log ablation markers (English; legacy tag via escape for old logs)
        _legacy_ablation = "\u6d88\u878d\u5b9e\u9a8c:"
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    for marker in ('Ablation experiment:', _legacy_ablation):
                        if marker in line:
                            name = line.strip().split(marker)[-1].strip()
                            if name:
                                return name
        except Exception:
            pass
        
        # 2) Infer from filename
        stem = log_file.stem
        import re
        
        # Support ghl_bd_ghl_bd_spark_ablation_{name}_{ts} (double prefix, root)
        prefix1 = 'ghl_bd_ghl_bd_spark_ablation_'
        if stem.startswith(prefix1):
            tail = stem[len(prefix1):]
            if '_' in tail:
                candidate = tail.rsplit('_', 1)[0]
            else:
                candidate = tail
            # Ignore pure timestamp candidates
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{2}[_: ]?\d{2}[_: ]?\d{2}", candidate):
                return ''
            return candidate
        
        # Support ghl_bd__ghl_bd_spark_ablation_{name}_{ts} (double prefix, subdir)
        prefix2 = 'ghl_bd__ghl_bd_spark_ablation_'
        if stem.startswith(prefix2):
            tail = stem[len(prefix2):]
            if '_' in tail:
                candidate = tail.rsplit('_', 1)[0]
            else:
                candidate = tail
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{2}[_: ]?\d{2}[_: ]?\d{2}", candidate):
                return ''
            return candidate
        
        # Support ghl_bd__spark_ablation_{name}_{ts}
        prefix3 = 'ghl_bd__spark_ablation_'
        if stem.startswith(prefix3):
            tail = stem[len(prefix3):]
            if '_' in tail:
                candidate = tail.rsplit('_', 1)[0]
            else:
                candidate = tail
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{2}[_: ]?\d{2}[_: ]?\d{2}", candidate):
                return ''
            return candidate
        
        # Support ghl_bd__spark_{name}_{ts}
        prefix4 = 'ghl_bd__spark_'
        if stem.startswith(prefix4):
            tail = stem[len(prefix4):]
            if '_' in tail:
                candidate = tail.rsplit('_', 1)[0]
            else:
                candidate = tail
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{2}[_: ]?\d{2}[_: ]?\d{2}", candidate):
                return ''
            return candidate

        # Support sabd_spark_ablation_{name}_{ts}
        prefix5 = 'sabd_spark_ablation_'
        if stem.startswith(prefix5):
            tail = stem[len(prefix5):]
            if '_' in tail:
                candidate = tail.rsplit('_', 1)[0]
            else:
                candidate = tail
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{2}[_: ]?\d{2}[_: ]?\d{2}", candidate):
                return ''
            return candidate
        
        # 3) Timestamp-style filename: infer config from log body
        import re
        if re.fullmatch(r"ghl_bd__spark_\d{4}-\d{2}-\d{2}-\d{2}_\d{2}_\d{2}", stem):
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Keyword hints for config flags
                    has_llm = 'use_llm_rerank": true' in content or "'use_llm_rerank': True" in content
                    has_graph = '"enabled": true' in content and 'graph' in content
                    has_mining = 'enable_hard_mining": true' in content or "'enable_hard_mining': True" in content
                    
                    logger.info(f"File {log_file.name}: LLM={has_llm}, Graph={has_graph}, Mining={has_mining}")
                    
                    if has_llm and has_graph and has_mining:
                        return 'full_model'
                    elif has_llm and not has_graph and has_mining:
                        return 'llm_mining'
                    elif has_llm and not has_graph and not has_mining:
                        return 'llm_only'
                    elif not has_llm and has_graph and not has_mining:
                        return 'graph_only'
                    elif not has_llm and not has_graph and has_mining:
                        return 'mining_only'
                    elif not has_llm and not has_graph and not has_mining:
                        return 'baseline'
            except Exception as e:
                logger.error(f"Failed to parse log content {log_file}: {e}")
                pass
        
        return ''
    
    def parse_log_file(self, log_file):
        """Parse one log file for metrics (JSON lines preferred)."""
        # Keep last epoch value per metric
        latest_values = {}
        latest_epochs = {}
        
        import json
        
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue
                    
                    parsed = None
                    if line.startswith('{') and line.endswith('}'):
                        try:
                            parsed = json.loads(line)
                        except Exception:
                            parsed = None
                    
                    # JSON metric lines
                    if isinstance(parsed, dict) and parsed.get('type') == 'metric':
                        label = str(parsed.get('label', '')).lower()
                        epoch = parsed.get('epoch', -1)

                        # recall_rate -> RR@K
                        if label.startswith('recall_rate'):
                            try:
                                k_val = int(parsed.get('k'))
                                rate_val = float(parsed.get('rate'))
                                rr_key = f"RR@{k_val}"
                                self._update_latest(latest_values, latest_epochs, rr_key, epoch, rate_val)
                            except Exception:
                                pass
                        
                        # value may be under 'value' or spread across keys
                        if 'value' in parsed and isinstance(parsed['value'], (int, float)):
                            value = float(parsed['value'])
                            self._update_latest(latest_values, latest_epochs, label, epoch, value)
                        else:
                            # Other numeric keys as metric values
                            for k, v in parsed.items():
                                if k in {'type', 'label', 'epoch', 'asctime', 'levelname', 'message'}:
                                    continue
                                if isinstance(v, (int, float)):
                                    metric_key = f"{label}.{k}" if label else k
                                    self._update_latest(latest_values, latest_epochs, metric_key, epoch, float(v))
                        continue
                    
                    # Plain-text dict dumps (single quotes, log prefix): regex extract
                    import re
                    if "type'" in line or '"type"' in line:
                        if 'metric' in line:
                            # label
                            m_label = re.search(r"label['\"]\s*[:=]\s*['\"]([^'\"]+)['\"]", line)
                            label = (m_label.group(1).lower() if m_label else '').strip()
                            # epoch
                            m_epoch = re.search(r"epoch['\"]\s*[:=]\s*(\d+)", line)
                            epoch = int(m_epoch.group(1)) if m_epoch else -1
                            # recall_rate: k and rate -> RR@K
                            if label.startswith('recall_rate'):
                                m_k = re.search(r"k['\"]\s*[:=]\s*(\d+)", line)
                                m_rate = re.search(r"rate['\"]\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+([eE][-+]?\d+)?)", line)
                                if m_k and m_rate:
                                    try:
                                        rr_key = f"RR@{int(m_k.group(1))}"
                                        rr_val = float(m_rate.group(1))
                                        self._update_latest(latest_values, latest_epochs, rr_key, epoch, rr_val)
                                    except Exception:
                                        pass
                            # value
                            m_value = re.search(r"value['\"]\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+([eE][-+]?\d+)?)", line)
                            if m_value and label:
                                try:
                                    value = float(m_value.group(1))
                                    self._update_latest(latest_values, latest_epochs, label, epoch, value)
                                    continue
                                except Exception:
                                    pass
                            # No value: try scattered keys (recall@1, etc.)
                            for metric_key in ['recall@1','recall@5','recall@10','mrr','map']:
                                pattern = metric_key.replace('@', '@?')  # tolerant @
                                m_k = re.search(rf"{re.escape(metric_key)}['\"]?\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+([eE][-+]?\d+)?)", line, re.IGNORECASE)
                                if m_k:
                                    try:
                                        metric_value = float(m_k.group(1))
                                        key_name = metric_key.lower()
                                        self._update_latest(latest_values, latest_epochs, key_name, epoch, metric_value)
                                    except Exception:
                                        pass
                            continue

                    # Plain text "recall@k: x" etc.
                    if 'recall@' in line.lower() or 'mrr' in line.lower() or 'map' in line.lower():
                        m = re.findall(r"(recall@\d+|mrr|map)\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+([eE][-+]?\d+)?)", line, flags=re.IGNORECASE)
                        for name, val, _ in m:
                            try:
                                latest_values[name.lower()] = float(val)
                            except Exception:
                                pass
        except Exception as e:
            logger.error(f"Failed to parse log file: {e}")
            return None
        
        # Map to main metric keys: RR@*, recall@*, mrr, map
        metrics = {}
        for key in list(latest_values.keys()):
            low = key.lower()
            if low.startswith('rr@'):
                metrics[key] = latest_values[key]
            elif low.startswith('recall@'):
                metrics[low] = latest_values[key]
            elif low.endswith('mrr') or low == 'mrr':
                metrics['mrr'] = latest_values[key]
            elif low.endswith('map') or low == 'map':
                metrics['map'] = latest_values[key]
        
        return metrics if metrics else None

    @staticmethod
    def _update_latest(latest_values: dict, latest_epochs: dict, label: str, epoch: int, value: float):
        prev_epoch = latest_epochs.get(label, -1)
        if epoch is None:
            epoch = -1
        if epoch >= prev_epoch:
            latest_epochs[label] = epoch
            latest_values[label] = value
    
    def validate_data_quality(self, df):
        """Validate dataframe ranges and RR@K monotonicity."""
        logger.info("Validating data quality...")
        
        issues = []
        
        # Out-of-range checks
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                if df[col].min() < 0:
                    issues.append(f"column {col} has negative values")
                if df[col].max() > 1:
                    issues.append(f"column {col} has values greater than 1")
        
        # RR@K monotonicity
        rr_cols = [c for c in df.columns if c.startswith('RR@')]
        if len(rr_cols) > 1:
            for idx, row in df.iterrows():
                rr_values = [row[c] for c in rr_cols if c in row and not pd.isna(row[c])]
                if len(rr_values) > 1:
                    if not all(rr_values[i] <= rr_values[i+1] for i in range(len(rr_values)-1)):
                        issues.append(f"config {idx} RR@K not non-decreasing: {dict(zip(rr_cols, rr_values))}")
        
        if issues:
            logger.warning(f"Data quality issues: {issues}")
        else:
            logger.info("Data quality checks passed")
        
        return issues

    def create_comparison_table(self):
        """Build comparison CSV from metrics."""
        if not self.metrics_data:
            logger.warning("No metric data found")
            return None
        
        df = pd.DataFrame(self.metrics_data)

        # Filter to selected configs if provided
        if self.selected_configs is not None and 'ablation_name' in df.columns:
            df = df[df['ablation_name'].isin(self.selected_configs)]
            if df.empty:
                logger.warning("No data for selected configs: %s", ','.join(self.selected_configs))
                return None
        
        df.set_index('ablation_name', inplace=True)

        # Duplicate index: aggregate (mean)
        if df.index.duplicated().any():
            df = df.groupby(level=0).mean(numeric_only=True)
        
        # Main metrics: RR@K first; rename recall@k -> RR@k
        rename_map = {c: c.replace('recall@', 'RR@') for c in df.columns if c.startswith('recall@')}
        if rename_map:
            df.rename(columns=rename_map, inplace=True)
        main_metrics = ['RR@1', 'RR@5', 'RR@10', 'RR@20', 'mrr', 'map']
        available_metrics = [m for m in main_metrics if m in df.columns]
        
        if not available_metrics:
            logger.warning("No main metrics found")
            return None
        
        comparison_df = df[available_metrics]
        
        self.validate_data_quality(comparison_df)
        
        output_file = self.results_dir / "ablation_comparison.csv"
        comparison_df.to_csv(output_file, encoding='utf-8')
        
        logger.info(f"Comparison table saved: {output_file}")
        return comparison_df
    
    def create_visualization(self, comparison_df):
        """Plot ablation figures (RR@K focused)."""
        if comparison_df is None or comparison_df.empty:
            logger.warning("No data to visualize")
            return

        import re
        sns.set_theme(context='talk', style='whitegrid', font='DejaVu Sans')
        sns.set_palette('tab10')

        desired_order = ['baseline', 'graph_only', 'mining_only', 'llm_only', 'llm_mining', 'full_model']

        # Sort RR columns by K
        rr_cols = [c for c in comparison_df.columns if c.upper().startswith('RR@')]
        def k_of(col):
            m = re.search(r"RR@(\d+)", col.upper())
            return int(m.group(1)) if m else 999
        rr_cols = sorted(rr_cols, key=k_of)

        # Correlation matrix (RR + MAP/MRR)
        corr_cols = rr_cols + [c for c in ['map', 'mrr'] if c in comparison_df.columns]
        corr_df = comparison_df[corr_cols].copy() if corr_cols else comparison_df.copy()

        fig, axes = plt.subplots(
            2, 2,
            figsize=(20, 14),
            gridspec_kw={'width_ratios': [1.3, 1.4], 'hspace': 0.25, 'wspace': 0.25},
            constrained_layout=True
        )
        fig.suptitle('Ablation Study (RR@K Focus)', fontsize=20, fontweight='bold')

        # 1) Grouped bar: RR@K per config
        ax1 = axes[0, 0]
        if rr_cols:
            ordered_index = [name for name in desired_order if name in comparison_df.index]
            bar_df = comparison_df.loc[ordered_index, rr_cols] if ordered_index else comparison_df[rr_cols]
            bar_df.plot(kind='bar', ax=ax1, width=0.82, edgecolor='white', linewidth=0.5)
            ax1.set_ylim(0, 1)
            ax1.set_ylabel('RR')
            ax1.set_title('RR@K (Grouped by Config)')
            ax1.legend(title='Metric', loc='upper right', frameon=False)
            ax1.grid(axis='y', alpha=0.3)
            ax1.tick_params(axis='x', rotation=20)
            try:
                containers = ax1.containers
                if containers:
                    bar_data = bar_df
                    max_col_per_row = bar_data.values.argmax(axis=1)
                    for row_idx, max_col_idx in enumerate(max_col_per_row):
                        cont = containers[max_col_idx]
                        if row_idx < len(cont):
                            ax1.bar_label([cont[row_idx]], labels=[f"{bar_data.iloc[row_idx, max_col_idx]:.2f}"],
                                          padding=2, fontsize=9)
            except Exception:
                pass
        else:
            comparison_df.plot(kind='bar', ax=ax1, width=0.85)

        # 2) Correlation heatmap
        ax2 = axes[0, 1]
        corr = corr_df.corr()
        
        abnormal_corr = []
        for i in range(len(corr.columns)):
            for j in range(i+1, len(corr.columns)):
                if abs(corr.iloc[i, j]) > 0.8 and corr.iloc[i, j] < -0.5:
                    abnormal_corr.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))
        
        if abnormal_corr:
            logger.warning(f"Abnormal strong negative correlation: {abnormal_corr}")
            logger.warning("May be due to small sample size or noisy data")
            
            logger.info("Trying more conservative correlation (Spearman)...")
            corr_spearman = corr_df.corr(method='spearman')
            if not corr_spearman.empty:
                logger.info("Using Spearman instead of Pearson")
                corr = corr_spearman
        
        sns.heatmap(
            corr,
            annot=True,
            cmap='YlOrRd',
            center=0,
            ax=ax2,
            fmt='.2f',
            annot_kws={'fontsize':9},
            cbar_kws={'shrink': 0.85, 'pad': 0.02},
            linewidths=0.5,
            linecolor='white',
            square=True
        )
        ax2.set_title('Correlation (RR@K, MAP/MRR)')

        # 3) Lines: RR@K vs K per config
        ax3 = axes[1, 0]
        if rr_cols:
            k_labels = [k_of(c) for c in rr_cols]
            markers = ['o', 's', '^', 'D', 'P', 'X', 'v', '*']
            linestyles = ['-', '--', '-.', ':', (0,(5,1)), (0,(3,1,1,1))]
            for i, (idx, row) in enumerate(comparison_df.iterrows()):
                y = [row[c] if c in comparison_df.columns else np.nan for c in rr_cols]
                ax3.plot(k_labels, y,
                         marker=markers[i % len(markers)],
                         linestyle=linestyles[i % len(linestyles)],
                         linewidth=2,
                         markersize=7,
                         label=idx)
            ax3.set_xticks(k_labels)
            ax3.set_ylim(0, 1)
            ax3.set_xlabel('K')
            ax3.set_ylabel('RR')
            ax3.set_title('RR@K per Config')
            ax3.grid(True, axis='y', alpha=0.3)
            ax3.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title='Config', frameon=False)

        # 4) % improvement over baseline (RR@K)
        ax4 = axes[1, 1]
        if rr_cols and 'baseline' in comparison_df.index:
            base = comparison_df.loc['baseline', rr_cols]
            improvement = (comparison_df[rr_cols].subtract(base, axis=1) / base.replace(0, np.nan)) * 100.0
            imp_df = improvement.drop(index=['baseline'], errors='ignore').T
            for i, col in enumerate(imp_df.columns):
                ax4.plot(imp_df.index.str.replace('RR@','').astype(int), imp_df[col].values,
                         marker=markers[i % len(markers)],
                         linestyle=linestyles[i % len(linestyles)],
                         linewidth=2,
                         markersize=7,
                         label=col)
            ax4.set_title('Improvement over Baseline (RR@K, %)')
            ax4.set_xlabel('K')
            ax4.set_ylabel('ΔRR (%)')
            ax4.grid(True, axis='y', alpha=0.3)
            ax4.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title='ablation_name', frameon=False)
        else:
            ax4.axis('off')

        # constrained_layout; avoid tight_layout vs colorbar
        try:
            fig.subplots_adjust(top=0.92, right=0.88)
        except Exception:
            pass

        output_file = self.results_dir / 'ablation_visualization.png'
        plt.savefig(output_file, dpi=350, bbox_inches='tight')
        logger.info(f"Visualization saved: {output_file}")
        plt.close(fig)
    
    def create_radar_chart(self, df, ax):
        """Radar chart (normalized)."""
        try:
            df_normalized = df.copy()
            for col in df_normalized.columns:
                df_normalized[col] = (df_normalized[col] - df_normalized[col].min()) / (df_normalized[col].max() - df_normalized[col].min())
            
            angles = np.linspace(0, 2 * np.pi, len(df_normalized.columns), endpoint=False).tolist()
            angles += angles[:1]  # close polygon
            
            colors = plt.cm.Set3(np.linspace(0, 1, len(df_normalized)))
            
            for i, (idx, row) in enumerate(df_normalized.iterrows()):
                values = row.values.tolist()
                values += values[:1]  # close
                
                ax.plot(angles, values, 'o-', linewidth=2, label=idx, color=colors[i])
                ax.fill(angles, values, alpha=0.25, color=colors[i])
            
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(df_normalized.columns)
            ax.set_ylim(0, 1)
            ax.set_title('Overall performance (radar)')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True)
            
        except Exception as e:
            logger.error(f"Radar chart failed: {e}")
            ax.text(0.5, 0.5, 'Radar chart failed', ha='center', va='center', transform=ax.transAxes)
    
    def generate_analysis_report(self, comparison_df):
        """Write Markdown analysis report."""
        report_file = self.results_dir / "ablation_analysis_report.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# Ablation experiment results report\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Overview\n\n")
            f.write("This report summarizes six ablation runs:\n\n")
            f.write("- **baseline**: Baseline — no LLM fusion, no graph, no hard mining\n")
            f.write("- **llm_only**: LLM fusion only — LLM reranking enabled\n")
            f.write("- **graph_only**: Graph + GNN only — graph neural network enabled\n")
            f.write("- **mining_only**: Hard hierarchical mining only — hard negative mining enabled\n")
            f.write("- **llm_mining**: LLM reranking + hard hierarchical mining\n")
            f.write("- **full_model**: Full model — all components enabled\n\n")
            
            if comparison_df is not None and not comparison_df.empty:
                f.write("## Performance\n\n")
                f.write("### Main metrics\n\n")
                f.write(comparison_df.to_markdown())
                f.write("\n\n")
                
                f.write("### Best per metric\n\n")
                for metric in comparison_df.columns:
                    best_idx = comparison_df[metric].idxmax()
                    best_value = comparison_df[metric].max()
                    f.write(f"- **{metric}**: {best_idx} ({best_value:.4f})\n")
                f.write("\n")
                
                f.write("### Component contribution\n\n")
                baseline_values = comparison_df.loc['baseline'] if 'baseline' in comparison_df.index else None
                
                if baseline_values is not None:
                    f.write("Improvement vs. baseline:\n\n")
                    for config in comparison_df.index:
                        if config != 'baseline':
                            f.write(f"#### {config}\n")
                            for metric in comparison_df.columns:
                                baseline_val = float(baseline_values[metric]) if pd.notna(baseline_values[metric]) else np.nan
                                current_val = float(comparison_df.loc[config, metric]) if pd.notna(comparison_df.loc[config, metric]) else np.nan
                                if np.isnan(baseline_val) or baseline_val == 0 or np.isnan(current_val):
                                    f.write(f"- {metric}: N/A\n")
                                else:
                                    improvement = ((current_val - baseline_val) / baseline_val) * 100.0
                                    f.write(f"- {metric}: {improvement:+.2f}%\n")
                            f.write("\n")
                
                f.write("## Conclusions\n\n")
                f.write("From the experiments:\n\n")
                f.write("1. How much each component contributes\n")
                f.write("2. Synergy between components\n")
                f.write("3. Recommended configuration\n\n")
            
            else:
                f.write("## Insufficient data\n\n")
                f.write("Could not extract enough metrics; check log files.\n\n")
        
        logger.info(f"Analysis report saved: {report_file}")
    
    def debug_metrics_data(self):
        """Log metrics DataFrame for debugging."""
        import re
        
        logger.info("Debugging metrics data...")
        logger.info(f"Found metrics for {len(self.metrics_data)} experiment(s)")
        
        for i, data in enumerate(self.metrics_data):
            logger.info(f"Experiment {i+1}: {data}")
        
        if self.metrics_data:
            df = pd.DataFrame(self.metrics_data)
            logger.info(f"Metrics shape: {df.shape}")
            logger.info(f"Columns: {list(df.columns)}")
            logger.info(f"Index: {list(df.index) if hasattr(df, 'index') else 'N/A'}")
            if 'ablation_name' in df.columns:
                logger.info(f"Ablation names: {df['ablation_name'].unique()}")
                
                timestamp_names = df['ablation_name'].unique()
                logger.info(f"Checking timestamp-like names: {timestamp_names}")
                if all(re.match(r'\d{4}-\d{2}-\d{2}-\d{2}_\d{2}_\d{2}', name) for name in timestamp_names):
                    logger.warning("Timestamp-like ablation names detected; trying manual mapping...")
                    self._manual_mapping_timestamps(df)
                else:
                    logger.info("Ablation names are not timestamp format; skip manual mapping")

    def _manual_mapping_timestamps(self, df):
        """Map timestamp placeholders to ablation config names."""
        timestamp_to_config = {
            'baseline': 'baseline',
            'llm_only': 'llm_only', 
            'graph_only': 'graph_only',
            'mining_only': 'mining_only',
            # llm_graph / graph_mining removed
            'llm_mining': 'llm_mining',
            'full_model': 'full_model'
        }
        
        for i, row in df.iterrows():
            old_name = row['ablation_name']
            if old_name in timestamp_to_config:
                new_name = timestamp_to_config[old_name]
                df.at[i, 'ablation_name'] = new_name
                logger.info(f"Map {old_name} -> {new_name}")
        
        for i, data in enumerate(self.metrics_data):
            old_name = data.get('ablation_name', '')
            if old_name in timestamp_to_config:
                new_name = timestamp_to_config[old_name]
                self.metrics_data[i]['ablation_name'] = new_name
                logger.info(f"Update raw metrics: {old_name} -> {new_name}")
        
        logger.info(f"Updated ablation names: {df['ablation_name'].unique()}")

    def run_analysis(self):
        """Run full analysis pipeline."""
        logger.info("Starting ablation results analysis...")
        
        self.load_experiment_results()
        
        self.extract_metrics_from_logs()
        
        self.debug_metrics_data()
        
        comparison_df = self.create_comparison_table()
        
        self.create_visualization(comparison_df)
        
        self.generate_analysis_report(comparison_df)
        
        logger.info("Analysis complete.")

def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze ablation experiment results")
    parser.add_argument("--results-dir", type=str, default="ablation_results",
                       help="Directory containing result JSON files")
    parser.add_argument("--configs", nargs='+', 
                       help="Only these config names, e.g. --configs baseline llm_only graph_only mining_only llm_mining full_model")
    parser.add_argument("--log-dir", type=str, default="result-logs",
                       help="Log directory path")
    
    args = parser.parse_args()
    
    analyzer = AblationResultAnalyzer(args.results_dir, selected_configs=args.configs)
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
