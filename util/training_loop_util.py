import logging

import numpy as np
from time import time

from torch import Tensor

from metrics.metric import cmAccuracy, cmPrecision, cmRecall
from metrics.ranking import RecallRate, RankingResultFile, generateRecommendationList, SunRanking
from util.llm_rerank import build_llm_reranker


def logConfusionMatrix(expRun, logger, metricName, metricValue, epoch):
    acc = cmAccuracy(metricValue)
    prec = cmPrecision(metricValue, False)
    recall = cmRecall(metricValue, False)
    f1 = 2 * (prec * recall) / (prec + recall + 1e-15)

    logger.info({
        'type': 'metric', 'label': metricName,
        'accuracy': np.float(acc),
        'precision': prec.cpu().numpy().tolist(),
        'recall': recall.cpu().numpy().tolist(),
        'f1': f1.cpu().numpy().tolist(),
        'confusion_matrix': metricValue.cpu().numpy().tolist(),
        'epoch': None
    })

    expRun.log_scalar(metricName + "_acc", acc, step=epoch)
    expRun.log_scalar(metricName + "_prec", prec[1], step=epoch)
    expRun.log_scalar(metricName + "_recall", recall[1], step=epoch)
    expRun.log_scalar(metricName + "_f1", f1[1], step=epoch)


import torch
from ignite.metrics.metrics_lambda import MetricsLambda  # adjust import if your ignite layout differs

def safe_convert(value):
    """
    Recursively convert values to JSON-serializable types.
    For ignite MetricsLambda, call compute() to obtain a concrete value.
    """
    if callable(value):
        try:
            val = value()
            return safe_convert(val)  # recurse
        except Exception:
            return str(value)
    elif isinstance(value, MetricsLambda):
        try:
            val = value.compute()
            return safe_convert(val)
        except Exception:
            return str(value)
    elif isinstance(value, torch.Tensor):
        try:
            return value.item()
        except Exception:
            return str(value)
    elif isinstance(value, dict):
        return {k: safe_convert(v) for k, v in value.items()}
    else:
        return value

def logMetrics(expRun, logger, metrics, epoch):
    for metricName, metricValue in metrics.items():
        safe_metric_value = safe_convert(metricValue)

        if isinstance(safe_metric_value, dict):
            log_entry = {'type': 'metric', 'label': metricName, 'epoch': epoch}
            log_entry.update(safe_metric_value)
            logger.info(log_entry)
        else:
            logger.info({
                'type': 'metric',
                'label': metricName,
                'value': safe_metric_value,
                'epoch': epoch
            })

        if isinstance(safe_metric_value, (int, float)):
            expRun.log_scalar(metricName, safe_metric_value, step=epoch)





def logRankingResult(expRun, logger, rankingClass, rankingScorer, bugReportDatabase, rankingResultFilePath, epoch, label=None, groupByMaster=True, recommendationListfn=generateRecommendationList):
    recallRateMetric = RecallRate(bugReportDatabase, groupByMaster = groupByMaster)
    rankingResultFile = RankingResultFile(rankingResultFilePath, bugReportDatabase) if rankingResultFilePath else None

    start_time = time()
    rankingScorer.pregenerateBugEmbedding(rankingClass.getAllBugs())

    rankingScorer.reset()

    positions = []

    # If _run.config has LLM settings, use LLM fusion reranking
    _run = expRun
    cfg = getattr(_run, 'config', None)
    if cfg:
        llm_api_base = cfg.get('llm_api_base')
        use_llm_rerank = cfg.get('use_llm_rerank', False)
        if use_llm_rerank and llm_api_base:
            llm_model_name = cfg.get('llm_model_name', 'qwen2.5-7b-instruct')
            fusion_weight = float(cfg.get('fusion_weight', 0.5))
            llm_topn = int(cfg.get('llm_topn', 50))
            fusion_mode = cfg.get('llm_fusion_mode', 'score')
            gating_threshold = float(cfg.get('llm_gating_threshold', 0.15))
            # optional conservative switches
            llm_use_bm25_prior = bool(cfg.get('llm_use_bm25_prior', False))
            llm_use_rrf = bool(cfg.get('llm_use_rrf', False))
            llm_diversify_tail = bool(cfg.get('llm_diversify_tail', False))
            llm_special_token_boost = bool(cfg.get('llm_special_token_boost', False))
            llm_auto_mode = bool(cfg.get('llm_auto_mode', False))
            llm_prompt_style = cfg.get('llm_prompt_style', 'simple')
            recommendationListfn = build_llm_reranker(
                bugReportDatabase,
                api_base=llm_api_base,
                model_name=llm_model_name,
                fusion_weight=fusion_weight,
                topn=llm_topn,
                fusion_mode=fusion_mode,
                gating_threshold=gating_threshold,
                use_bm25_prior=llm_use_bm25_prior,
                use_rrf=llm_use_rrf,
                diversify_tail=llm_diversify_tail,
                special_token_boost=llm_special_token_boost,
                auto_mode=llm_auto_mode,
                prompt_style=llm_prompt_style,
            )

    for i, duplicateBugId in enumerate(rankingClass.getDuplicateBugs()):
        candidates = rankingClass.getCandidateList(duplicateBugId)

        if i > 0 and i % 500 == 0:
            logger.info('RR calculation - {} duplicate reports were processed'.format(i))

        if len(candidates) == 0:
            if isinstance(rankingClass, SunRanking):
                # If the window of days is too small to contain a duplicate bug, so this can happen.
                logging.getLogger().warning("Bug {} has 0 candidates!".format(duplicateBugId))
            else:
                # This shouldn't happen with the other methodologies
                raise Exception("Bug {} has 0 candidates!".format(duplicateBugId))

            recommendation = candidates
        else:
            recommendation = recommendationListfn(duplicateBugId, candidates, rankingScorer)

        # Update the metrics
        pos, correct_cand = recallRateMetric.update(duplicateBugId, recommendation)

        positions.append(pos)

        if rankingResultFile:
            rankingResultFile.update(duplicateBugId, recommendation, pos, correct_cand)

    recallRateResult = recallRateMetric.compute()

    end_time = time()
    nDupBugs = len(rankingClass.getDuplicateBugs())
    duration = end_time - start_time

    label = "_%s" % label if label and len(label) > 0 else ""

    logger.info(
        '[{}] Throughput: {} bugs per second (bugs={} ,seconds={})'.format(label, (nDupBugs / duration), nDupBugs, duration))

    for k, rate in recallRateResult.items():
        hit = recallRateMetric.hitsPerK[k]
        total = recallRateMetric.nDuplicate
        logger.info({
                'type': "metric", 
                'label': 'recall_rate%s' % (label), 
                'k': k, 
                'rate': rate, 
                'hit': hit,
                'total': total,
                'epoch': epoch
            }
        )

        expRun.log_scalar('recall_rate%s_%d' % (label, k), rate, step=epoch)

    valid_queries = np.asarray(positions)
    MAP_sum = (1 / valid_queries).sum()
    MAP = MAP_sum / valid_queries.shape[0]
    expRun.log_scalar('MAP', MAP, step=epoch)

    logger.info({
            'type': "metric", 
            'label': 'MAP', 
            'value': MAP, 
            'sum': MAP_sum, 
            'total': valid_queries.shape[0],
            'epoch': epoch
        }
    )

    logger.info('{}'.format(positions))
