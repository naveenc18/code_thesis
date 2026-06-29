#!/usr/bin/env python3
"""
Aggregate two-stage evaluation metrics across seeds and compute 95% CI.
t_{0.025, 2} = 4.303 for n=3 seeds.
"""

import argparse
import json
import logging
import os
import numpy as np
from pathlib import Path

_logger = logging.getLogger(__name__)
T_CRIT = 4.303  # t_{0.025, 2} for 95% CI with n=3


def ci(values):
    values = np.array(values, dtype=float)
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    margin = T_CRIT * std / np.sqrt(len(values))
    return mean, mean - margin, mean + margin


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')

    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', required=True,
                        help='Base results dir containing seed_042/, seed_043/, seed_044/')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    args = parser.parse_args()

    # Load per-seed metrics
    seed_metrics = {}
    for seed in args.seeds:
        json_path = Path(args.results_dir) / f'seed_0{seed}' / 'two_stage_evaluation_metrics.json'
        if not json_path.exists():
            _logger.error(f'Missing: {json_path}')
            raise FileNotFoundError(json_path)
        with open(json_path) as f:
            seed_metrics[seed] = json.load(f)
        _logger.info(f'Loaded seed {seed}: {json_path}')

    # Metrics to aggregate from each section
    stage_keys = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
                  'auc_roc', 'auc_pr', 'ece', 'mce', 'brier_score']
    summary_keys = ['localization_accuracy', 'disease_accuracy', 'cascading_accuracy']

    aggregated = {'stage1_localization': {}, 'stage2_disease': {}, 'summary': {}}

    for section, keys in [('stage1_localization', stage_keys),
                           ('stage2_disease', stage_keys)]:
        for key in keys:
            vals = [seed_metrics[s][section][key] for s in args.seeds
                    if key in seed_metrics[s][section]]
            if vals:
                mean, lo, hi = ci(vals)
                aggregated[section][key] = {
                    'mean': round(mean, 4),
                    'ci_95': [round(lo, 4), round(hi, 4)],
                    'per_seed': {s: round(seed_metrics[s][section][key], 4)
                                 for s in args.seeds}
                }

    for key in summary_keys:
        vals = [seed_metrics[s]['summary'][key] for s in args.seeds
                if key in seed_metrics[s]['summary']]
        if vals:
            mean, lo, hi = ci(vals)
            aggregated['summary'][key] = {
                'mean': round(mean, 4),
                'ci_95': [round(lo, 4), round(hi, 4)],
                'per_seed': {s: round(seed_metrics[s]['summary'][key], 4)
                             for s in args.seeds}
            }

    # Save aggregated JSON
    out_json = Path(args.results_dir) / 'two_stage_aggregated_metrics.json'
    with open(out_json, 'w') as f:
        json.dump(aggregated, f, indent=2)
    _logger.info(f'Saved aggregated metrics to {out_json}')

    # Print summary report
    report_lines = []
    report_lines.append('=' * 70)
    report_lines.append('TWO-STAGE PIPELINE — AGGREGATED METRICS (3 seeds, 95% CI)')
    report_lines.append(f'Seeds: {args.seeds}   t_crit = {T_CRIT}')
    report_lines.append('=' * 70)

    for section_label, section_key in [('STAGE 1: LOCALIZATION', 'stage1_localization'),
                                        ('STAGE 2: DISEASE CLASSIFICATION', 'stage2_disease')]:
        report_lines.append(f'\n{section_label}')
        report_lines.append('-' * 70)
        for key, data in aggregated[section_key].items():
            mean = data['mean']
            lo, hi = data['ci_95']
            per = '  '.join([f"s{s}={data['per_seed'][s]}" for s in args.seeds])
            report_lines.append(f"  {key:<22s}: {mean:.4f}  [{lo:.4f}, {hi:.4f}]   ({per})")

    report_lines.append('\nSUMMARY')
    report_lines.append('-' * 70)
    for key, data in aggregated['summary'].items():
        mean = data['mean']
        lo, hi = data['ci_95']
        per = '  '.join([f"s{s}={data['per_seed'][s]}" for s in args.seeds])
        report_lines.append(f"  {key:<25s}: {mean:.4f}  [{lo:.4f}, {hi:.4f}]   ({per})")

    report_lines.append('\n' + '=' * 70)
    report = '\n'.join(report_lines)
    print(report)

    out_txt = Path(args.results_dir) / 'two_stage_aggregated_report.txt'
    with open(out_txt, 'w') as f:
        f.write(report)
    _logger.info(f'Saved report to {out_txt}')


if __name__ == '__main__':
    main()
