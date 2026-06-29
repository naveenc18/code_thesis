#!/usr/bin/env python3
"""
Single-model evaluation script for EGD image classification.

Evaluates a trained checkpoint on a test set and produces:
  - Overall metrics: accuracy, macro F1, AUC-PR, AUC-ROC
  - Per-class metrics: precision, recall, F1, support (CSV)
  - Calibration metrics: ECE, MCE, Brier Score with reliability diagram
  - Confusion matrix: annotated heatmap (PNG)
  - Clinical error report: missed disease and false-positive analysis
  - Explainability: Grad-CAM (CNN) or Attention Rollout (ViT) saliency maps

Intended to be called once per seed. To train and evaluate across multiple
seeds and aggregate confidence intervals, use scripts/multi_seed_training.py.

Usage:
    python validate.py --config configs/val/vit_base_224.yaml
    python validate.py --checkpoint output/.../model_best.pth.tar \
                       --data-dir data/test --class-map data/class_mapping.json

See docs/evaluation.md for full usage guide and output file descriptions.
"""
import argparse
import json
import logging
import os
import time
import csv
import yaml
from contextlib import suppress
from functools import partial
from sys import maxsize
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix
from dotenv import load_dotenv

from timm.data import create_dataset, create_loader, resolve_data_config, ImageNetInfo, infer_imagenet_subset
from timm.layers import apply_test_time_pool
from timm.models import create_model
from timm.utils import AverageMeter, setup_default_logging, set_jit_fuser, ParseKwargs

from detector.utils.eval import save_confusion_matrix_heatmap, calculate_auc_roc_scores, calculate_auc_pr_scores
from detector.utils.calibration import get_calibration_metrics, plot_calibration_curve
from detector.utils.confusion_analysis import (
    compute_per_class_metrics,
    compute_confusion_matrix_detailed,
    plot_confusion_matrix_detailed,
    save_confusion_analysis_csv,
    generate_clinical_error_report
)
from detector.utils.efficiency_metrics import generate_efficiency_report, print_efficiency_report
from detector.utils.explainability_gradcam import (
    analyze_gradcam_batch,
    generate_gradcam_summary_report,
    analyze_attention_rollout_batch,
    generate_attention_rollout_summary_report,
    is_vision_transformer,
)

load_dotenv()

try:
    from apex import amp
    has_apex = True
except ImportError:
    has_apex = False

try:
    from functorch.compile import memory_efficient_fusion
    has_functorch = True
except ImportError as e:
    has_functorch = False

has_compile = hasattr(torch, 'compile')


_FMT_EXT = {
    'json': '.json',
    'json-record': '.json',
    'json-split': '.json',
    'parquet': '.parquet',
    'csv': '.csv',
}

# Note: LABELS will be dynamically loaded from class_map during execution
# Default fallback for when class_map is not available
DEFAULT_LABELS = OrderedDict({
    0: 'class_0',
    1: 'class_1',
})

DATA_DIR = os.getenv('DATA_DIR')
CLASS_MAP = os.getenv('CLASS_MAP')

torch.backends.cudnn.benchmark = True
_logger = logging.getLogger('inference')

# The first arg parser parses out only the --config argument, this argument is used to
# load a yaml file containing key-values that override the defaults for the main parser below
config_parser = parser = argparse.ArgumentParser(description='Validation Config', add_help=False)
parser.add_argument('-c', '--config', default='', type=str, metavar='FILE',
                    help='YAML config file specifying default arguments')

parser = argparse.ArgumentParser(description='PyTorch Esophagitis Inference')
parser.add_argument('data', nargs='?', metavar='DIR', const=None,
                    help='path to dataset (*deprecated*, use --data-dir)')
parser.add_argument('--data-dir', metavar='DIR', default=DATA_DIR,
                    help='path to dataset (root dir)')
parser.add_argument('--dataset', metavar='NAME', default='',
                    help='dataset type + name ("<type>/<name>") (default: ImageFolder or ImageTar if empty)')
parser.add_argument('--split', metavar='NAME', default='validation',
                    help='dataset split (default: validation)')
parser.add_argument('--model', '-m', metavar='MODEL', default='resnet50',
                    help='model architecture (default: resnet50)')
parser.add_argument('-j', '--workers', default=2, type=int, metavar='N',
                    help='number of data loading workers (default: 2)')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N', help='mini-batch size (default: 256)')
parser.add_argument('--img-size', default=None, type=int,
                    metavar='N', help='Input image dimension, uses model default if empty')
parser.add_argument('--in-chans', type=int, default=None, metavar='N',
                    help='Image input channels (default: None => 3)')
parser.add_argument('--input-size', default=None, nargs=3, type=int, metavar='N',
                    help='Input all image dimensions (d h w, e.g. --input-size 3 224 224), uses model default if empty')
parser.add_argument('--use-train-size', action='store_true', default=False,
                    help='force use of train input size, even when test size is specified in pretrained cfg')
parser.add_argument('--crop-pct', default=None, type=float,
                    metavar='N', help='Input image center crop pct')
parser.add_argument('--crop-mode', default=None, type=str,
                    metavar='N', help='Input image crop mode (squash, border, center). Model default if None.')
parser.add_argument('--mean', type=float, nargs='+', default=None, metavar='MEAN',
                    help='Override mean pixel value of dataset')
parser.add_argument('--std', type=float,  nargs='+', default=None, metavar='STD',
                    help='Override std deviation of of dataset')
parser.add_argument('--interpolation', default='', type=str, metavar='NAME',
                    help='Image resize interpolation type (overrides model)')
parser.add_argument('--num-classes', type=int, default=None,
                    help='Number classes in dataset')
parser.add_argument('--class-map', default=CLASS_MAP, type=str, metavar='FILENAME',
                    help='path to class to idx mapping file (default: "")')
parser.add_argument('--log-freq', default=10, type=int,
                    metavar='N', help='batch logging frequency (default: 10)')
parser.add_argument('--checkpoint', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--pretrained', dest='pretrained', action='store_true',
                    help='use pre-trained model')
parser.add_argument('--num-gpu', type=int, default=1,
                    help='Number of GPUS to use')
parser.add_argument('--test-pool', dest='test_pool', action='store_true',
                    help='enable test time pool')
parser.add_argument('--channels-last', action='store_true', default=False,
                    help='Use channels_last memory layout')
parser.add_argument('--device', default='cuda', type=str,
                    help="Device (accelerator) to use.")
parser.add_argument('--amp', action='store_true', default=False,
                    help='use Native AMP for mixed precision training')
parser.add_argument('--amp-dtype', default='float16', type=str,
                    help='lower precision AMP dtype (default: float16)')
parser.add_argument('--model-dtype', default=None, type=str,
                   help='Model dtype override (non-AMP) (default: float32)')
parser.add_argument('--fuser', default='', type=str,
                    help="Select jit fuser. One of ('', 'te', 'old', 'nvfuser')")
parser.add_argument('--model-kwargs', nargs='*', default={}, action=ParseKwargs)
parser.add_argument('--torchcompile-mode', type=str, default=None,
                    help="torch.compile mode (default: None).")

scripting_group = parser.add_mutually_exclusive_group()
scripting_group.add_argument('--torchscript', default=False, action='store_true',
                             help='torch.jit.script the full model')
scripting_group.add_argument('--torchcompile', nargs='?', type=str, default=None, const='inductor',
                             help="Enable compilation w/ specified backend (default: inductor).")
scripting_group.add_argument('--aot-autograd', default=False, action='store_true',
                             help="Enable AOT Autograd support.")

parser.add_argument('--results-dir', type=str, default=None,
                    help='folder for output results')
parser.add_argument('--results-file', type=str, default=None,
                    help='results filename (relative to results-dir)')
parser.add_argument('--results-format', type=str, nargs='+', default=['csv'],
                    help='results format (one of "csv", "json", "json-split", "parquet")')
parser.add_argument('--results-separate-col', action='store_true', default=False,
                    help='separate output columns per result index.')
parser.add_argument('--topk', default=1, type=int,
                    metavar='N', help='Top-k to output to CSV')
parser.add_argument('--fullname', action='store_true', default=False,
                    help='use full sample name in output (not just basename).')
parser.add_argument('--filename-col', type=str, default='filename',
                    help='name for filename / sample name column')
parser.add_argument('--index-col', type=str, default='index',
                    help='name for output indices column(s)')
parser.add_argument('--label-col', type=str, default='label',
                    help='name for output indices column(s)')
parser.add_argument('--output-col', type=str, default=None,
                    help='name for logit/probs output column(s)')
parser.add_argument('--output-type', type=str, default='prob',
                    help='output type colum ("prob" for probabilities, "logit" for raw logits)')
parser.add_argument('--label-type', type=str, default='description',
                    help='type of label to output, one of  "none", "name", "description", "detailed"')
parser.add_argument('--include-index', action='store_true', default=False,
                    help='include the class index in results')
parser.add_argument('--exclude-output', action='store_true', default=False,
                    help='exclude logits/probs from results, just indices. topk must be set !=0.')
parser.add_argument('--no-console-results', action='store_true', default=False,
                    help='disable printing the inference results to the console')
parser.add_argument('--metrics-avg', type=str, default='macro',
                    choices=['micro', 'macro', 'weighted'],
                    help='Enable precision, recall, F1-score calculation and specify the averaging method.')
parser.add_argument('--compute-calibration', action=argparse.BooleanOptionalAction, default=True,
                    help='Compute calibration metrics (ECE, MCE, Brier Score)')
parser.add_argument('--compute-confusion-analysis', action=argparse.BooleanOptionalAction, default=True,
                    help='Compute detailed confusion matrix analysis')
parser.add_argument('--compute-clinical-report', action=argparse.BooleanOptionalAction, default=True,
                    help='Generate clinical error analysis report')
parser.add_argument('--compute-efficiency', action='store_true', default=False,
                    help='Compute efficiency metrics (FLOPs, parameters, latency)')
parser.add_argument('--compute-gradcam', action='store_true', default=False,
                    help='Generate Grad-CAM visualizations for explainability analysis')
parser.add_argument('--gradcam-num-samples', type=int, default=10,
                    help='Number of samples to generate Grad-CAM visualizations for')

def _resolve_device(device_arg: str) -> torch.device:
    """Use CUDA when available; fall back to CPU with a clear warning."""
    if device_arg.startswith('cuda') and not torch.cuda.is_available():
        _logger.warning(
            'CUDA requested (%s) but no GPU is visible. Using CPU — '
            'submit via sbatch/srun on a GPU node for full test-set eval.',
            device_arg,
        )
        return torch.device('cpu')
    return torch.device(device_arg)


def _parse_args():
    # Do we have a config file to parse?
    args_config, remaining = config_parser.parse_known_args()
    if args_config.config:
        with open(args_config.config, 'r') as f:
            cfg = yaml.safe_load(f)
            parser.set_defaults(**cfg)

    # The main arg parser parses the rest of the args, the usual
    # defaults will have been overridden if config file specified.
    args = parser.parse_args(remaining)

    return args

def main():
    setup_default_logging()
    args = _parse_args()

    # might as well try to do something useful...
    args.pretrained = args.pretrained or not args.checkpoint

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = _resolve_device(args.device)

    model_dtype = None
    if args.model_dtype:
        assert args.model_dtype in ('float32', 'float16', 'bfloat16')
        model_dtype = getattr(torch, args.model_dtype)

    # resolve AMP arguments based on PyTorch / Apex availability
    amp_autocast = suppress
    if args.amp:
        assert model_dtype is None or model_dtype == torch.float32, 'float32 model dtype must be used with AMP'
        assert args.amp_dtype in ('float16', 'bfloat16')
        amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
        amp_autocast = partial(torch.autocast, device_type=device.type, dtype=amp_dtype)
        _logger.info('Running inference in mixed precision with native PyTorch AMP.')
    else:
        _logger.info('Running inference in float32. AMP not enabled.')

    if args.fuser:
        set_jit_fuser(args.fuser)

    # create model
    in_chans = 3
    if args.in_chans is not None:
        in_chans = args.in_chans
    elif args.input_size is not None:
        in_chans = args.input_size[0]

    model = create_model(
        args.model,
        num_classes=args.num_classes,
        in_chans=in_chans,
        pretrained=args.pretrained,
        checkpoint_path=args.checkpoint,
        **args.model_kwargs,
    )
    if args.num_classes is None:
        assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
        args.num_classes = model.num_classes

    _logger.info(
        f'Model {args.model} created, param count: {sum([m.numel() for m in model.parameters()])}')

    data_config = resolve_data_config(vars(args), model=model)
    test_time_pool = False
    if args.test_pool:
        model, test_time_pool = apply_test_time_pool(model, data_config)

    model = model.to(device=device, dtype=model_dtype)
    model.eval()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    if args.torchscript:
        model = torch.jit.script(model)
    elif args.torchcompile:
        assert has_compile, 'A version of torch w/ torch.compile() is required for --compile, possibly a nightly.'
        torch._dynamo.reset()
        model = torch.compile(model, backend=args.torchcompile, mode=args.torchcompile_mode)
    elif args.aot_autograd:
        assert has_functorch, "functorch is needed for --aot-autograd"
        model = memory_efficient_fusion(model)

    if args.num_gpu > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(args.num_gpu)))

    if args.class_map and os.path.splitext(args.class_map)[-1].lower() == '.json':
        with open(args.class_map, 'r') as f:
            args.class_map = json.load(f)

    root_dir = args.data or args.data_dir
    dataset = create_dataset(
        root=root_dir,
        name=args.dataset,
        split=args.split,
        class_map=args.class_map,
    )

    if test_time_pool:
        data_config['crop_pct'] = 1.0

    workers = 1 if 'tfds' in args.dataset or 'wds' in args.dataset else args.workers
    loader = create_loader(
        dataset,
        batch_size=args.batch_size,
        use_prefetcher=True,
        num_workers=workers,
        device=device,
        img_dtype=model_dtype or torch.float32,
        **data_config,
    )

    to_label = None
    if args.label_type in ('name', 'description', 'detail'):
        imagenet_subset = infer_imagenet_subset(model)
        if imagenet_subset is not None:
            dataset_info = ImageNetInfo(imagenet_subset)
            if args.label_type == 'name':
                to_label = lambda x: dataset_info.index_to_label_name(x)
            elif args.label_type == 'detail':
                to_label = lambda x: dataset_info.index_to_description(x, detailed=True)
            else:
                to_label = lambda x: dataset_info.index_to_description(x)
        else:
            # Use class_map if available, otherwise use default names
            if isinstance(args.class_map, dict):
                # Detect class_map format: either {0: "name"} or {"name": 0}
                first_key = next(iter(args.class_map.keys()))
                if isinstance(first_key, int) or (isinstance(first_key, str) and first_key.isdigit()):
                    # Format: {0: "class_name", 1: "class_name", ...}
                    idx_to_name = {int(k): v for k, v in args.class_map.items()}
                else:
                    # Format: {"class_name": 0, "class_name": 1, ...} - flip it
                    idx_to_name = {v: k for k, v in args.class_map.items()}
                to_label = lambda x: idx_to_name.get(int(x), str(x))
            else:
                to_label = lambda x: DEFAULT_LABELS.get(int(x), str(x))
    if to_label is not None:
        to_label = np.vectorize(to_label)

    top_k = min(args.topk, args.num_classes)
    batch_time = AverageMeter()
    end = time.time()
    all_indices = []
    all_labels = []
    all_outputs = []
    all_preds = []
    all_targets = []
    all_probabilities = []  # For AUC calculation
    use_probs = args.output_type == 'prob'
    with torch.inference_mode():
        for batch_idx, (input, target) in enumerate(loader):

            with amp_autocast():
                output = model(input)

            predictions = torch.argmax(output, dim=1)
            all_preds.append(predictions.cpu())
            all_targets.append(target.cpu())
            
            # Always compute probabilities for AUC calculation
            probabilities = output.softmax(-1)
            all_probabilities.extend(probabilities.float().cpu().numpy())

            if use_probs:
                output = output.softmax(-1)

            if top_k:
                output, indices = output.topk(top_k)
                np_indices = indices.cpu().numpy()
                if args.include_index:
                    all_indices.append(np_indices)
                if to_label is not None:
                    np_labels = to_label(np_indices)
                    all_labels.append(np_labels)

            all_outputs.append(output.float().cpu().numpy())
         

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if batch_idx % args.log_freq == 0:
                _logger.info('Predict: [{0}/{1}] Time {batch_time.val:.3f} ({batch_time.avg:.3f})'.format(
                    batch_idx, len(loader), batch_time=batch_time))

    all_indices = np.concatenate(all_indices, axis=0) if all_indices else None
    all_labels = np.concatenate(all_labels, axis=0) if all_labels else None
    all_outputs = np.concatenate(all_outputs, axis=0).astype(np.float32)
    filenames = loader.dataset.filenames(basename=not args.fullname)

    output_col = args.output_col or ('prob' if use_probs else 'logit')
    data_dict = {args.filename_col: filenames}
    if args.results_separate_col and all_outputs.shape[-1] > 1:
        if all_indices is not None:
            for i in range(all_indices.shape[-1]):
                data_dict[f'{args.index_col}_{i}'] = all_indices[:, i]
        if all_labels is not None:
            for i in range(all_labels.shape[-1]):
                data_dict[f'{args.label_col}_{i}'] = all_labels[:, i]
        for i in range(all_outputs.shape[-1]):
            data_dict[f'{output_col}_{i}'] = all_outputs[:, i]
    else:
        if all_indices is not None:
            if all_indices.shape[-1] == 1:
                all_indices = all_indices.squeeze(-1)
            data_dict[args.index_col] = list(all_indices)
        if all_labels is not None:
            if all_labels.shape[-1] == 1:
                all_labels = all_labels.squeeze(-1)
            data_dict[args.label_col] = list(all_labels)
        if all_outputs.shape[-1] == 1:
            all_outputs = all_outputs.squeeze(-1)
        data_dict[output_col] = list(all_outputs)

    df = pd.DataFrame(data=data_dict)

    metric_results = {}
    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    all_probabilities = np.array(all_probabilities)
    
    f1 = f1_score(all_targets, all_preds, average=args.metrics_avg, zero_division=0)
    cm = confusion_matrix(all_targets, all_preds)

    # Calculate AUC scores
    auc_roc_scores = calculate_auc_roc_scores(all_targets, all_probabilities, args.num_classes)
    auc_roc = auc_roc_scores['auc']

    auc_pr_scores = calculate_auc_pr_scores(all_targets, all_probabilities, args.num_classes)
    auc_pr = auc_pr_scores['auc_macro']

    metric_results = {
        'auc_pr': round(auc_pr, 4),
        f'{args.metrics_avg}_f1_score': round(f1, 4),
        'auc_roc': round(auc_roc, 4),
    }
    
    # ===== TIER 1: CALIBRATION ANALYSIS =====
    calibration_results = {}
    if args.compute_calibration:
        _logger.info("\nComputing calibration metrics (ECE, MCE, Brier Score)...")
        calibration_metrics = get_calibration_metrics(all_targets, all_probabilities, n_bins=10)
        calibration_results = {
            'ece': round(calibration_metrics['ece'], 4),
            'mce': round(calibration_metrics['mce'], 4),
            'brier_score': round(calibration_metrics['brier_score'], 4),
        }
        metric_results.update(calibration_results)
        _logger.info(f"  ECE: {calibration_results['ece']:.4f}")
        _logger.info(f"  MCE: {calibration_results['mce']:.4f}")
        _logger.info(f"  Brier Score: {calibration_results['brier_score']:.4f}")
    


    results = OrderedDict(
        **metric_results,
        img_size=data_config['input_size'][-1],
        interpolation=data_config['interpolation'],
    )

    results_filename = args.results_file
    if results_filename:
        filename_no_ext, ext = os.path.splitext(results_filename)
        if ext and ext in _FMT_EXT.values():
            # if filename provided with one of expected ext,
            # remove it as it will be added back
            results_filename = filename_no_ext
    else:
        # base default filename on model name + img-size
        img_size = data_config["input_size"][1]
        results_filename = f'{args.model}-{img_size}'

    if args.results_dir:
        os.makedirs(args.results_dir, exist_ok=True)
        metrics_filename = os.path.join(args.results_dir, f'metrics_{results_filename}.json')
        confusion_matrix_filename = os.path.join(args.results_dir, f'confusion_matrix_{results_filename}.png')
        results_filename = os.path.join(args.results_dir, f'samples_{results_filename}')
    else:
        metrics_filename = f'metrics_{results_filename}.json'
        confusion_matrix_filename = f'confusion_matrix_{results_filename}.png'
        results_filename = f'samples_{results_filename}'

    # ===== TIER 1: DETAILED CONFUSION ANALYSIS =====
    if args.compute_confusion_analysis:
        _logger.info("\nComputing detailed confusion matrix analysis...")
        
        # Get class names from class_map or use defaults
        if isinstance(args.class_map, dict):
            # Detect class_map format and convert to {index: name} format
            first_key = next(iter(args.class_map.keys()))
            if isinstance(first_key, int) or (isinstance(first_key, str) and first_key.isdigit()):
                # Format: {0: "class_name", 1: "class_name", ...}
                sorted_classes = sorted([(int(k), v) for k, v in args.class_map.items()], key=lambda x: x[0])
            else:
                # Format: {"class_name": 0, "class_name": 1, ...} - flip it
                sorted_classes = sorted([(v, k) for k, v in args.class_map.items()], key=lambda x: x[0])
            class_names = [name for _, name in sorted_classes]
        else:
            # Use default class names
            class_names = [f'class_{i}' for i in range(args.num_classes)]
        
        # Save confusion analysis CSVs with proper base path
        base_filename = os.path.basename(results_filename)
        confusion_base_path = os.path.join(args.results_dir, f'confusion_{base_filename}') if args.results_dir else f'confusion_{base_filename}'
        
        confusion_paths = save_confusion_analysis_csv(all_targets, all_preds, class_names, confusion_base_path)
        _logger.info(f"  Per-class metrics: {confusion_paths['per_class_metrics']}")
        _logger.info(f"  Detailed metrics: {confusion_paths['detailed_metrics']}")
        _logger.info(f"  Confusion matrix: {confusion_paths['confusion_matrix']}")
        
        # Plot normalized confusion matrix
        confusion_plot_path = confusion_base_path + '_normalized.png'
        plot_confusion_matrix_detailed(cm, class_names, confusion_plot_path, normalize=True, 
                                       title="Confusion Matrix (Normalized)")
        _logger.info(f"  Normalized CM plot: {confusion_plot_path}")
    
    # ===== TIER 1: CALIBRATION CURVE PLOT =====
    if args.compute_calibration and args.results_dir:
        _logger.info("Plotting calibration curve...")
        base_filename = os.path.basename(results_filename)
        calibration_curve_path = os.path.join(args.results_dir, f'calibration_curve_{base_filename}.png')
        plot_calibration_curve(all_targets, all_probabilities, calibration_curve_path, n_bins=10)
        _logger.info(f"  Calibration curve: {calibration_curve_path}")
    
    # ===== TIER 1: CLINICAL ERROR REPORT =====
    if args.compute_clinical_report:
        _logger.info("Generating clinical error analysis report...")
        
        # Get class names if not already loaded
        if 'class_names' not in locals():
            if isinstance(args.class_map, dict):
                # Detect class_map format and convert to {index: name} format
                first_key = next(iter(args.class_map.keys()))
                if isinstance(first_key, int) or (isinstance(first_key, str) and first_key.isdigit()):
                    # Format: {0: "class_name", 1: "class_name", ...}
                    sorted_classes = sorted([(int(k), v) for k, v in args.class_map.items()], key=lambda x: x[0])
                else:
                    # Format: {"class_name": 0, "class_name": 1, ...} - flip it
                    sorted_classes = sorted([(v, k) for k, v in args.class_map.items()], key=lambda x: x[0])
                class_names = [name for _, name in sorted_classes]
            else:
                class_names = [f'class_{i}' for i in range(args.num_classes)]
        
        base_filename = os.path.basename(results_filename)
        report_path = os.path.join(args.results_dir, f'clinical_error_report_{base_filename}.txt') if args.results_dir else f'clinical_error_report_{base_filename}.txt'
        
        report_text = generate_clinical_error_report(all_targets, all_preds, class_names, report_path)
        _logger.info("Clinical error report generated:")
        for line in report_text.split('\n'):
            if line.strip():
                _logger.info(f"  {line}")
    
    # ===== TIER 2: EFFICIENCY METRICS =====
    if args.compute_efficiency:
        _logger.info("\nComputing efficiency metrics...")
        try:
            # Determine input shape from data config
            input_shape = (1, data_config.get('input_size')[0], data_config.get('input_size')[1], data_config.get('input_size')[2])
            
            efficiency_report = generate_efficiency_report(
                model=model,
                input_shape=input_shape,
                device=device,
            )
            
            # Print efficiency report
            print_efficiency_report(efficiency_report)
            
            # Save efficiency report to JSON
            if args.results_dir:
                base_filename = os.path.basename(results_filename)
                efficiency_json_path = os.path.join(args.results_dir, f'efficiency_{base_filename}.json')
            else:
                efficiency_json_path = f'efficiency_{results_filename}.json'
            
            with open(efficiency_json_path, 'w') as f:
                json.dump(efficiency_report, f, indent=2)
            _logger.info(f"Efficiency report saved to {efficiency_json_path}")
            
            # Add efficiency metrics to results
            metric_results['model_parameters'] = efficiency_report['parameters']['total_parameters']
            metric_results['flops'] = efficiency_report['flops']['total_flops']
            metric_results['latency_ms'] = efficiency_report['inference_performance']['latency_ms_mean']
            metric_results['throughput_imgs_per_sec'] = efficiency_report['inference_performance']['throughput_imgs_per_sec']
            
        except Exception as e:
            _logger.error(f"Error computing efficiency metrics: {e}")
    
    # ===== TIER 2: EXPLAINABILITY - GRAD-CAM OR ATTENTION ROLLOUT =====
    if args.compute_gradcam:
        _logger.info("\nGenerating explainability visualizations...")
        
        # Determine which explainability method to use based on model architecture
        use_attention_rollout = is_vision_transformer(model)
        explainability_type = "Attention Rollout" if use_attention_rollout else "Grad-CAM"
        _logger.info(f"Using {explainability_type} for model: {args.model}")
        
        try:
            # Ensure we have class_names for explainability
            if 'class_names' not in locals():
                if isinstance(args.class_map, dict):
                    first_key = next(iter(args.class_map.keys()))
                    if isinstance(first_key, int) or (isinstance(first_key, str) and first_key.isdigit()):
                        sorted_classes = sorted([(int(k), v) for k, v in args.class_map.items()], key=lambda x: x[0])
                    else:
                        sorted_classes = sorted([(v, k) for k, v in args.class_map.items()], key=lambda x: x[0])
                    class_names = [name for _, name in sorted_classes]
                else:
                    class_names = [f'class_{i}' for i in range(args.num_classes)]
            
            # Create class name dict for analysis
            class_names_dict = {i: name for i, name in enumerate(class_names)}
            
            # Create output directory
            if args.results_dir:
                explainability_output_dir = os.path.join(args.results_dir, f'{explainability_type.lower().replace(" ", "_")}_visualizations')
            else:
                explainability_output_dir = f'{explainability_type.lower().replace(" ", "_")}_visualizations'
            
            os.makedirs(explainability_output_dir, exist_ok=True)
            
            _logger.warning(f"Collecting sample images for {explainability_type} (this may take a moment)...")
            
            # Collect sample images and predictions
            sample_images = []
            sample_preds = []
            sample_probs = []
            sample_targets = []
            
            with torch.inference_mode():
                for batch_idx, (input_batch, target_batch) in enumerate(loader):
                    sample_images.append(input_batch.cpu())
                    sample_targets.append(target_batch.cpu())
                    
                    # Get predictions for this batch
                    with amp_autocast():
                        output = model(input_batch.to(device))
                    
                    preds = output.argmax(dim=1).cpu().numpy()
                    probs = output.softmax(-1).cpu().numpy()
                    
                    sample_preds.extend(preds)
                    sample_probs.extend(probs)
                    
                    # Limit to first few batches for efficiency
                    if batch_idx >= 2:  # Analyze 2-3 batches worth of samples
                        break
            
            sample_images = torch.cat(sample_images, dim=0)
            sample_preds = np.array(sample_preds)
            sample_probs = np.array(sample_probs)
            sample_targets = torch.cat(sample_targets, dim=0).numpy()
            
            # Generate visualizations using appropriate method
            explain_model = model.module if hasattr(model, 'module') else model
            if use_attention_rollout:
                # Use Attention Rollout for Vision Transformers
                explainability_analysis = analyze_attention_rollout_batch(
                    model=explain_model,
                    images=sample_images,
                    predictions=sample_preds,
                    probabilities=sample_probs,
                    class_names=class_names_dict,
                    output_dir=explainability_output_dir,
                    targets=sample_targets,
                    num_samples=min(args.gradcam_num_samples, len(sample_preds)),
                    image_size=tuple(data_config['input_size'][1:]),  # (H, W)
                    patch_size=16,  # Standard ViT patch size, could be made configurable
                    device=device,
                )
                report_generator = generate_attention_rollout_summary_report
                report_prefix = 'attention_rollout_summary'
            else:
                # Use Grad-CAM for CNNs
                explainability_analysis = analyze_gradcam_batch(
                    model=explain_model,
                    images=sample_images,
                    predictions=sample_preds,
                    probabilities=sample_probs,
                    class_names=class_names_dict,
                    output_dir=explainability_output_dir,
                    num_samples=min(args.gradcam_num_samples, len(sample_preds)),
                    device=device,
                )
                report_generator = generate_gradcam_summary_report
                report_prefix = 'gradcam_summary'
            
            _logger.info(f"Generated {explainability_analysis.get('total_visualizations_saved', 0)} {explainability_type} visualizations")
            
            # Generate summary report
            if args.results_dir:
                base_filename = os.path.basename(results_filename)
                explainability_report_path = os.path.join(args.results_dir, f'{report_prefix}_{base_filename}.txt')
            else:
                explainability_report_path = f'{report_prefix}_{results_filename}.txt'
            
            report_generator(explainability_analysis, explainability_report_path)
            _logger.info(f"{explainability_type} summary report saved to {explainability_report_path}")
            
        except Exception as e:
            _logger.error(f"Error generating {explainability_type} visualizations: {e}")
            import traceback
            traceback.print_exc()

    for fmt in args.results_format:
        save_results(df, results_filename, fmt)

    write_metric_results(metrics_filename, results, format='json')
    
    # Skip legacy confusion matrix heatmap - already plotted in Tier 1 analysis
    # save_confusion_matrix_heatmap(cm, list(LABELS.values()), confusion_matrix_filename)

    if not args.no_console_results:
        print(f'--result')
        print(df.set_index(args.filename_col).to_json(orient='index', indent=4))


def save_results(df, results_filename, results_format='csv', filename_col='filename'):
    np.set_printoptions(threshold=maxsize)
    results_filename += _FMT_EXT[results_format]
    if results_format == 'parquet':
        df.set_index(filename_col).to_parquet(results_filename)
    elif results_format == 'json':
        df.set_index(filename_col).to_json(results_filename, indent=4, orient='index')
    elif results_format == 'json-records':
        df.to_json(results_filename, lines=True, orient='records')
    elif results_format == 'json-split':
        df.to_json(results_filename, indent=4, orient='split', index=False)
    else:
        df.to_csv(results_filename, index=False)


def write_metric_results(results_file, results, format='csv'):
    with open(results_file, mode='w') as cf:
        if format == 'json':
            json.dump(results, cf, indent=4)
        else:
            if not isinstance(results, (list, tuple)):
                results = [results]
            if not results:
                return
            dw = csv.DictWriter(cf, fieldnames=results[0].keys())
            dw.writeheader()
            for r in results:
                dw.writerow(r)
            cf.flush()


if __name__ == '__main__':
    main()