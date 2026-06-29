#!/usr/bin/env python3
"""
Multi-seed training framework for assessing model robustness and reproducibility.

This script trains a model multiple times with different random seeds, then evaluates
each checkpoint and aggregates metrics with confidence intervals (95% CI).

Key Benefits:
- Demonstrates training stability across different initializations
- Provides confidence intervals on all metrics (robustness assessment)
- Shows variance in model learning across seeds
- Strengthens thesis claims about model reliability

Usage:
    # Train with 3 seeds using config file
    python scripts/multi_seed_training.py \
        --train-config configs/train/thesis_resnet50.yaml \
        --num-seeds 3 \
        --output-base ./results/multi_seed_training \
        --gpus 1

    # Custom seeds, held-out test split, explainability
    python scripts/multi_seed_training.py \
        --train-config configs/train/thesis_vits_gastro5m.yaml \
        --seeds 42 43 44 \
        --output-base ./results/vits_grad \
        --eval-split test \
        --compute-gradcam \
        --gradcam-num-samples 10
"""

import argparse
import json
import logging
import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import copy

import numpy as np
import pandas as pd
import yaml

_logger = logging.getLogger(__name__)


def setup_logging(output_dir):
    """Setup logging to file and console."""
    log_dir = Path(output_dir) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f'multi_seed_training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return str(log_file)


def load_train_config(config_path):
    """Load training configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_training(args, train_config, seed, seed_dir, device_id):
    """
    Run training script with a specific random seed.
    
    Args:
        args: Command line arguments
        train_config: Training configuration dict
        seed: Random seed value
        seed_dir: Directory to save seed-specific checkpoint
        device_id: GPU device ID to use
        
    Returns:
        tuple: (success, checkpoint_path)
    """
    os.makedirs(seed_dir, exist_ok=True)
    
    # Create a seed-specific config by copying and modifying
    seed_config = copy.deepcopy(train_config)
    
    # Update output directory to seed-specific path
    base_output = seed_config.get('output', 'output/train')
    seed_output = os.path.join(base_output, f'seed_{seed:03d}')
    seed_config['output'] = seed_output
    
    # Set seed
    seed_config['seed'] = seed
    
    # Write temporary seed-specific config
    seed_config_path = os.path.join(seed_dir, f'train_seed_{seed}.yaml')
    with open(seed_config_path, 'w') as f:
        yaml.dump(seed_config, f)
    
    # Build train.py command
    cmd = [
        sys.executable, 'train.py',
        '--config', seed_config_path,
        '--device', f'cuda:{device_id}',
    ]
    
    # Add optional arguments from CLI
    if args.distributed:
        cmd.extend(['--distributed', '--rank', str(device_id)])
    
    _logger.info(f"\n{'='*80}")
    _logger.info(f"Running TRAINING with seed {seed:03d} on device cuda:{device_id}")
    _logger.info(f"Output directory: {seed_output}")
    _logger.info(f"Config file: {seed_config_path}")
    _logger.info(f"Command: {' '.join(cmd)}")
    _logger.info(f"{'='*80}\n")
    
    # Set environment variables for reproducibility
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(seed)
    env['CUDA_VISIBLE_DEVICES'] = str(device_id)
    
    try:
        result = subprocess.run(
            cmd,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env,
            capture_output=False,  # Show output in real-time
            text=True,
            timeout=args.timeout,
        )
        
        if result.returncode != 0:
            _logger.error(f"Training failed for seed {seed:03d}")
            return False, None
        
        _logger.info(f"✓ Training succeeded for seed {seed:03d}")
        
        # Find best checkpoint
        checkpoint_path = find_best_checkpoint(seed_output)
        if checkpoint_path:
            _logger.info(f"  Best checkpoint: {checkpoint_path}")
            return True, checkpoint_path
        else:
            _logger.warning(f"Could not find checkpoint for seed {seed:03d}")
            return False, None
    
    except subprocess.TimeoutExpired:
        _logger.error(f"Training timed out for seed {seed:03d} after {args.timeout}s")
        return False, None
    except Exception as e:
        _logger.error(f"Error running training for seed {seed:03d}: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def find_best_checkpoint(output_dir):
    """
    Find best checkpoint in output directory.
    Looks for model_best.pth.tar or latest checkpoint.
    """
    best_checkpoint = os.path.join(output_dir, 'model_best.pth.tar')
    if os.path.exists(best_checkpoint):
        return best_checkpoint
    
    # Fallback: look for any .pth or .tar file
    for root, dirs, files in os.walk(output_dir):
        for file in sorted(files, reverse=True):
            if file.endswith('.pth.tar') or file.endswith('.pth'):
                return os.path.join(root, file)
    
    return None


def _load_per_class_metrics_from_csv(seed_eval_dir, seed):
    """
    Load per-class metrics from confusion analysis CSV file.
    
    Args:
        seed_eval_dir: Directory containing evaluation results
        seed: Seed number for file naming
        
    Returns:
        Dict with per-class metrics (precision, recall, f1, support for each class)
    """
    metrics = {}
    
    # Look for per-class metrics CSV
    csv_pattern = os.path.join(seed_eval_dir, f'confusion_*_seed_{seed:03d}_results_per_class_metrics.csv')
    csv_files = list(Path(seed_eval_dir).glob(f'confusion_*_seed_{seed:03d}_results_per_class_metrics.csv'))
    
    if not csv_files:
        # Try alternative naming pattern
        csv_files = list(Path(seed_eval_dir).glob('confusion_*_per_class_metrics.csv'))
    
    if csv_files:
        csv_path = str(csv_files[0])
        try:
            df = pd.read_csv(csv_path)
            # DataFrame should have columns: Class, Precision, Recall (Sensitivity), F1-Score, Support
            for _, row in df.iterrows():
                class_name = row['Class']
                class_idx = row.get('Class Index', None)
                
                # Extract metrics for each class
                # Format as class_<metric_name> for consistency with JSON format
                prefix = f"{class_name}"
                
                metrics[f"{prefix}_precision"] = float(row.get('Precision', 0))
                metrics[f"{prefix}_recall"] = float(row.get('Recall (Sensitivity)', 0))
                metrics[f"{prefix}_f1"] = float(row.get('F1-Score', 0))
                metrics[f"{prefix}_support"] = int(row.get('Support', 0))
        except Exception as e:
            _logger.warning(f"Could not load per-class metrics from CSV: {e}")
    
    return metrics


def run_multi_seed_evaluation(args, checkpoints, train_config):
    """
    Run validation on all trained checkpoints using multi-seed evaluation script.
    
    Args:
        args: Command line arguments
        checkpoints: Dict mapping seed -> checkpoint_path
        train_config: Training configuration (used to get data_dir, etc.)
        
    Returns:
        Dict mapping seed -> validation metrics
    """
    _logger.info(f"\n{'='*80}")
    _logger.info("Running EVALUATION on all trained checkpoints")
    _logger.info(f"{'='*80}\n")
    
    # Create evaluation config
    eval_config = {
        'num_seeds': len(checkpoints),
        'checkpoints': checkpoints,
        'model': train_config.get('model', 'resnet50'),
        'data_dir': train_config.get('data_dir'),
        'class_map': train_config.get('class_map'),
        'batch_size': args.eval_batch_size,
        'workers': train_config.get('workers', 4),
        'num_classes': train_config.get('num_classes'),
        'split': args.eval_split,
        'device': 'cuda',
        'results_dir': args.output_base,
        'compute_gradcam': args.compute_gradcam,
        'gradcam_num_samples': args.gradcam_num_samples,
        'metrics_avg': args.metrics_avg,
    }
    
    # Write evaluation config
    eval_config_path = os.path.join(args.output_base, 'multi_seed_eval_config.yaml')
    with open(eval_config_path, 'w') as f:
        yaml.dump(eval_config, f)
    
    # For now, we'll run validation on each checkpoint individually
    # and collect results
    evaluation_results = {}
    
    for seed, checkpoint_path in checkpoints.items():
        if checkpoint_path is None:
            _logger.warning(f"Skipping validation for seed {seed:03d} (no checkpoint)")
            continue
        
        seed_eval_dir = os.path.join(args.output_base, f'seed_{seed:03d}_eval')
        os.makedirs(seed_eval_dir, exist_ok=True)
        
        _logger.info(f"\nValidating seed {seed:03d}: {checkpoint_path}")
        
        # Build validate.py command
        cmd = [
            sys.executable, 'validate.py',
            '--checkpoint', checkpoint_path,
            '--model', train_config.get('model', 'resnet50'),
            '--data-dir', train_config.get('data_dir'),
            '--split', args.eval_split,
            '--batch-size', str(args.eval_batch_size),
            '--workers', str(train_config.get('workers', 4)),
            '--num-classes', str(train_config.get('num_classes')),
            '--results-dir', seed_eval_dir,
            '--results-file', f'seed_{seed:03d}_results',
            '--results-format', 'json',
            '--device', 'cuda',
            '--metrics-avg', args.metrics_avg,
            '--compute-calibration',
            '--compute-confusion-analysis',
            '--compute-efficiency',
        ]

        if args.compute_clinical_report:
            cmd.append('--compute-clinical-report')
        if args.compute_gradcam:
            cmd.extend([
                '--compute-gradcam',
                '--gradcam-num-samples', str(args.gradcam_num_samples),
            ])
        
        if train_config.get('class_map'):
            cmd.extend(['--class-map', train_config['class_map']])
        
        env = os.environ.copy()
        env['PYTHONHASHSEED'] = str(seed)
        
        try:
            result = subprocess.run(
                cmd,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                env=env,
                capture_output=True,
                text=True,
                timeout=args.eval_timeout,
            )
            
            if result.returncode != 0:
                _logger.error(f"Validation failed for seed {seed:03d}")
                _logger.error(result.stderr)
                continue
            
            # Load metrics from JSON
            metrics_path = os.path.join(seed_eval_dir, f'metrics_seed_{seed:03d}_results.json')
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
                
                # Also load per-class metrics from confusion analysis CSV
                # to get metrics for all classes, not just class 1
                per_class_metrics = _load_per_class_metrics_from_csv(seed_eval_dir, seed)
                metrics.update(per_class_metrics)
                
                evaluation_results[seed] = metrics
                _logger.info(f"✓ Validation succeeded for seed {seed:03d}")
            else:
                _logger.warning(f"Metrics file not found: {metrics_path}")
        
        except subprocess.TimeoutExpired:
            _logger.error(f"Validation timed out for seed {seed:03d}")
        except Exception as e:
            _logger.error(f"Error validating seed {seed:03d}: {e}")
    
    return evaluation_results


def aggregate_metrics(evaluation_results):
    """
    Aggregate metrics across seeds and compute confidence intervals.
    
    Args:
        evaluation_results: Dict mapping seed -> metrics dict
        
    Returns:
        Dict with aggregated metrics and CI
    """
    if not evaluation_results:
        return {}
    
    # Get all metric keys from first result
    first_result = next(iter(evaluation_results.values()))
    metric_keys = set(first_result.keys())
    
    # Filter out redundant class1-specific metrics (they're covered by class name-based metrics)
    # Skip: precision_class1, sensitivity_class1, specificity_class1, etc.
    exclude_patterns = ['class1', 'interpolation']  # class1 is redundant, interpolation is config
    metric_keys = {k for k in metric_keys if not any(pattern in k for pattern in exclude_patterns)}
    
    aggregated = {}
    
    for key in metric_keys:
        try:
            # Extract values for this metric across seeds
            values = []
            for seed, metrics in evaluation_results.items():
                val = metrics.get(key)
                if val is not None and not isinstance(val, (dict, list, str)):
                    try:
                        values.append(float(val))
                    except (TypeError, ValueError):
                        continue
            
            if len(values) < 2:
                continue
            
            values_array = np.array(values)
            mean = np.mean(values_array)
            std = np.std(values_array, ddof=1)
            sem = std / np.sqrt(len(values))  # Standard error of mean
            ci_lower = mean - 4.303 * sem  # 95% CI, t(0.025, df=2) for n=3 seeds
            ci_upper = mean + 4.303 * sem
            
            aggregated[key] = {
                'mean': float(mean),
                'std': float(std),
                'ci_lower': float(ci_lower),
                'ci_upper': float(ci_upper),
                'n_seeds': len(values),
                'individual_values': [float(v) for v in values],
            }
        except Exception as e:
            _logger.warning(f"Could not aggregate metric {key}: {e}")
            continue
    
    return aggregated


def generate_training_report(args, seeds, checkpoints, training_results, evaluation_results, aggregated_metrics):
    """
    Generate comprehensive multi-seed training report.
    
    Args:
        args: Command line arguments
        seeds: List of seed values
        checkpoints: Dict mapping seed -> checkpoint_path
        training_results: Dict mapping seed -> (success, checkpoint_path)
        evaluation_results: Dict mapping seed -> validation metrics
        aggregated_metrics: Aggregated metrics with CI
    """
    report_path = os.path.join(args.output_base, 'multi_seed_training_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("MULTI-SEED TRAINING REPORT".center(100) + "\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Output Directory: {args.output_base}\n\n")
        
        # Training Summary
        f.write("TRAINING SUMMARY\n")
        f.write("-" * 100 + "\n")
        f.write(f"Number of seeds: {len(seeds)}\n")
        f.write(f"Seeds used: {seeds}\n")
        f.write(f"Total trainings: {len(training_results)}\n")
        f.write(f"Successful trainings: {sum(1 for _, (success, _) in training_results.items() if success)}\n\n")
        
        f.write("TRAINING DETAILS\n")
        f.write("-" * 100 + "\n")
        for seed in seeds:
            success, checkpoint = training_results.get(seed, (False, None))
            status = "✓ SUCCESS" if success else "✗ FAILED"
            checkpoint_str = checkpoint if checkpoint else "N/A"
            f.write(f"  Seed {seed:03d}: {status}\n")
            f.write(f"    Checkpoint: {checkpoint_str}\n\n")
        
        # Evaluation Summary
        f.write("\nEVALUATION SUMMARY\n")
        f.write("-" * 100 + "\n")
        f.write(f"Evaluated checkpoints: {len(evaluation_results)}\n\n")
        
        # Aggregated Metrics
        f.write("\nAGGREGATED METRICS (Mean ± 95% CI)\n")
        f.write("-" * 100 + "\n")
        f.write("Metric".ljust(40) + "Mean".rjust(15) + "Std".rjust(15) + "95% CI".rjust(30) + "\n")
        f.write("-" * 100 + "\n")
        
        for metric_name, stats in sorted(aggregated_metrics.items()):
            mean = stats['mean']
            std = stats['std']
            ci_lower = stats['ci_lower']
            ci_upper = stats['ci_upper']
            ci_range = f"[{ci_lower:.4f}, {ci_upper:.4f}]"
            
            f.write(f"{metric_name.ljust(40)}{mean:>15.4f}{std:>15.4f}{ci_range:>30}\n")
        
        # Individual Seed Results
        f.write("\n\nINDIVIDUAL SEED RESULTS\n")
        f.write("-" * 100 + "\n")
        for seed in seeds:
            f.write(f"\nSeed {seed:03d}:\n")
            if seed in evaluation_results:
                metrics = evaluation_results[seed]
                for key, val in sorted(metrics.items()):
                    # Skip redundant class1 metrics and config settings
                    if 'class1' in key or key == 'interpolation':
                        continue
                    if not isinstance(val, (dict, list)):
                        f.write(f"  {key}: {val}\n")
            else:
                f.write("  No evaluation results\n")
        
        # Robustness Analysis
        f.write("\n\nROBUSTNESS ANALYSIS\n")
        f.write("-" * 100 + "\n")
        f.write("""
The multi-seed evaluation demonstrates model robustness and reproducibility:

1. STABILITY: Low standard deviation indicates consistent learning across random initializations
2. CONFIDENCE: Confidence intervals provide statistical bounds on expected performance
3. GENERALIZATION: Variance shows sensitivity to initialization - lower variance = more robust

INTERPRETATION:
- If std < mean * 0.05: Model is very stable across seeds (robust)
- If std ~ mean * 0.05-0.10: Model is reasonably stable
- If std > mean * 0.10: Model shows high sensitivity to initialization (less robust)

RECOMMENDATIONS:
- Use these confidence intervals in thesis to demonstrate statistical rigor
- Report: "Model achieves X% accuracy (mean ± CI%) across N seeds"
- Lower CI ranges strengthen claims about deployment reliability
        """)
        
        f.write("\n" + "=" * 100 + "\n")
    
    _logger.info(f"\nTraining report saved to: {report_path}")
    return report_path


def save_aggregated_metrics_json(aggregated_metrics, output_path):
    """Save aggregated metrics to JSON file."""
    with open(output_path, 'w') as f:
        json.dump(aggregated_metrics, f, indent=2)
    _logger.info(f"Aggregated metrics saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Multi-seed training and evaluation framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--train-config', required=True, type=str,
        help='Path to training configuration YAML file (required)'
    )
    parser.add_argument(
        '--num-seeds', type=int, default=3,
        help='Number of seeds to train with (default: 3)'
    )
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=None,
        help='Specific seeds to use (e.g., --seeds 42 43 44). Overrides --num-seeds'
    )
    parser.add_argument(
        '--seed-start', type=int, default=42,
        help='Starting seed number when generating seeds automatically (default: 42)'
    )
    parser.add_argument(
        '--output-base', type=str, default=None,
        help='Base output directory for all results (default: ./results/multi_seed_training)'
    )
    parser.add_argument(
        '--eval-batch-size', type=int, default=256,
        help='Batch size for evaluation (default: 256)'
    )
    parser.add_argument(
        '--gpus', type=int, default=1,
        help='Number of GPUs available (for cycling through device IDs, default: 1)'
    )
    parser.add_argument(
        '--distributed', action='store_true',
        help='Use distributed training (if supported by train.py)'
    )
    parser.add_argument(
        '--timeout', type=int, default=86400,
        help='Timeout per training in seconds (default: 86400 = 24 hours)'
    )
    parser.add_argument(
        '--skip-evaluation', action='store_true',
        help='Skip evaluation phase (only run training)'
    )
    parser.add_argument(
        '--eval-split', type=str, default='test',
        help='Dataset split for post-training evaluation (default: test). Use val/validation for dev set.'
    )
    parser.add_argument(
        '--compute-gradcam', action='store_true',
        help='Generate Grad-CAM (CNN) or Attention Rollout (ViT) visualizations per seed'
    )
    parser.add_argument(
        '--gradcam-num-samples', type=int, default=10,
        help='Number of explainability visualizations per seed (default: 10)'
    )
    parser.add_argument(
        '--eval-timeout', type=int, default=None,
        help='Timeout per seed evaluation in seconds (default: 7200 with --compute-gradcam, else 1800)'
    )
    parser.add_argument(
        '--metrics-avg', type=str, default='macro', choices=['micro', 'macro', 'weighted'],
        help='Averaging for F1 and related metrics during evaluation (default: macro)'
    )
    parser.add_argument(
        '--compute-clinical-report', action='store_true', default=True,
        help='Generate clinical error analysis report (default: enabled)'
    )
    parser.add_argument(
        '--no-clinical-report', action='store_false', dest='compute_clinical_report',
        help='Skip clinical error report generation'
    )
    
    args = parser.parse_args()

    if args.eval_timeout is None:
        args.eval_timeout = 7200 if args.compute_gradcam else 1800
    
    # Setup output directory
    if args.output_base is None:
        args.output_base = f"results/multi_seed_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(args.output_base, exist_ok=True)
    
    # Setup logging
    setup_logging(args.output_base)
    
    _logger.info("\n" + "=" * 100)
    _logger.info("MULTI-SEED TRAINING FRAMEWORK".center(100))
    _logger.info("=" * 100 + "\n")
    
    # Load training config
    if not os.path.exists(args.train_config):
        _logger.error(f"Training config not found: {args.train_config}")
        return 1
    
    train_config = load_train_config(args.train_config)
    _logger.info(f"Loaded training config from: {args.train_config}")
    _logger.info(f"Model: {train_config.get('model')}")
    _logger.info(f"Epochs: {train_config.get('epochs')}")
    _logger.info(f"Batch size: {train_config.get('batch_size')}\n")
    
    # Determine seeds
    if args.seeds:
        seeds = args.seeds
    else:
        seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    
    _logger.info(f"Training with {len(seeds)} seeds: {seeds}")
    if not args.skip_evaluation:
        _logger.info(f"Evaluation split: {args.eval_split}")
        _logger.info(f"Explainability: {'enabled' if args.compute_gradcam else 'disabled'}"
                     + (f' ({args.gradcam_num_samples} samples/seed)' if args.compute_gradcam else ''))
        _logger.info(f"Eval timeout per seed: {args.eval_timeout}s\n")
    else:
        _logger.info('')
    
    # PHASE 1: TRAINING
    _logger.info("\n" + "=" * 100)
    _logger.info("PHASE 1: TRAINING".center(100))
    _logger.info("=" * 100 + "\n")
    
    training_results = {}
    checkpoints = {}
    
    for idx, seed in enumerate(seeds):
        device_id = idx % args.gpus  # Cycle through GPUs if multiple available
        
        seed_dir = os.path.join(args.output_base, f'seed_{seed:03d}_training')
        success, checkpoint = run_training(args, train_config, seed, seed_dir, device_id)
        
        training_results[seed] = (success, checkpoint)
        if success:
            checkpoints[seed] = checkpoint
    
    # Summary of training
    successful_seeds = sum(1 for success, _ in training_results.values() if success)
    _logger.info(f"\n{'='*100}")
    _logger.info(f"TRAINING PHASE COMPLETE: {successful_seeds}/{len(seeds)} successful")
    _logger.info(f"{'='*100}\n")
    
    if successful_seeds == 0:
        _logger.error("No successful trainings. Exiting.")
        return 1
    
    # PHASE 2: EVALUATION
    if not args.skip_evaluation:
        _logger.info("\n" + "=" * 100)
        _logger.info("PHASE 2: EVALUATION".center(100))
        _logger.info("=" * 100 + "\n")
        
        evaluation_results = run_multi_seed_evaluation(args, checkpoints, train_config)
        
        if evaluation_results:
            # Aggregate metrics
            aggregated_metrics = aggregate_metrics(evaluation_results)
            
            # Save aggregated metrics
            metrics_json_path = os.path.join(args.output_base, 'multi_seed_aggregated_metrics.json')
            save_aggregated_metrics_json(aggregated_metrics, metrics_json_path)
            
            # Generate report
            report_path = generate_training_report(
                args, seeds, checkpoints, training_results, evaluation_results, aggregated_metrics
            )
        else:
            _logger.warning("No evaluation results collected")
    else:
        _logger.info("Skipping evaluation phase as requested")
    
    _logger.info(f"\n{'='*100}")
    _logger.info("MULTI-SEED TRAINING COMPLETE".center(100))
    _logger.info(f"Results saved to: {args.output_base}".center(100))
    _logger.info(f"{'='*100}\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
