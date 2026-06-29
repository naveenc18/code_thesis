#!/usr/bin/env python3
"""
Two-Stage Cascading Model Evaluation Pipeline (Unified Test Directory)
- Data location: /path/to/data/test/ with folders like stomach_normal/, esophagus_diseased/, etc.
- Stage 1: Localization model predicts location from image
- Stage 2: Uses PREDICTED location to route to correct disease model
- Single evaluation pass with cascading predictions
"""

import argparse
import json
import logging
import math
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')

from PIL import Image
from torchvision import transforms
from timm.models import create_model
from timm.data import resolve_data_config

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from detector.utils.calibration import get_calibration_metrics, plot_calibration_curve
from detector.utils.confusion_analysis import plot_confusion_matrix_detailed, generate_clinical_error_report
from detector.utils.eval import calculate_auc_roc_scores, calculate_auc_pr_scores
from detector.utils.explainability_gradcam import analyze_attention_rollout_batch, is_vision_transformer

_logger = logging.getLogger('two_stage_unified')

# CORRECTED CLASS MAPPING: Match the localization model's training class order
# The model was trained with: duodenum=0, esophagus=1, stomach=2
# NOT the hardcoded order that was causing 80% accuracy drop!
LOCATION_CLASSES = {'duodenum': 0, 'esophagus': 1, 'stomach': 2}
LOCATION_NAMES = {v: k for k, v in LOCATION_CLASSES.items()}


class TwoStageCascadeEvaluator:
    """Evaluate two-stage pipeline with unified test directory and predicted routing"""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.localization_model = None
        self.specialized_models = {}
        self.class_maps = {}
        self.transform = None
        
    def load_model(self, checkpoint_path, num_classes):
        """Load model from checkpoint"""
        model = create_model('vit_small_patch16_224', num_classes=num_classes, pretrained=False)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
            model.load_state_dict(state_dict)
        else:
            model.load_state_dict(checkpoint)
        
        _logger.info(f"✓ Loaded from {Path(checkpoint_path).name}")
        return model.to(self.device).eval()
    
    def load_class_map(self, class_map_path):
        """Load JSON class mapping"""
        with open(class_map_path, 'r') as f:
            return json.load(f)
    
    def extract_location_classes(self, unified_class_map, location):
        """Extract location-specific classes from unified class map"""
        prefix = f"{location}_"
        location_classes = {}
        idx = 0
        
        for class_name in sorted(unified_class_map.keys()):
            if class_name.startswith(prefix):
                # Remove prefix for display
                display_name = class_name[len(prefix):]
                location_classes[idx] = display_name
                idx += 1
        
        return location_classes
    
    def build_global_disease_map(self):
        """Build mapping from (location, local_idx) to global_idx"""
        global_idx = 0
        local_to_global = {}  # (location, local_idx) -> global_idx
        global_to_name = {}   # global_idx -> full_name (location_disease)
        
        for location in sorted(['stomach', 'esophagus', 'duodenum']):
            if location in self.class_maps:
                for local_idx in sorted(self.class_maps[location].keys()):
                    disease_name = self.class_maps[location][local_idx]
                    full_name = f"{location}_{disease_name}"
                    local_to_global[(location, local_idx)] = global_idx
                    global_to_name[global_idx] = full_name
                    global_idx += 1
        
        return local_to_global, global_to_name
    
    def convert_to_global_disease_idx(self, location, local_idx, local_to_global):
        """Convert local disease index to global index"""
        return local_to_global.get((location, local_idx), -1)
    
    def setup_models(self):
        """Load all models"""
        _logger.info("\n" + "="*80)
        _logger.info("LOADING MODELS")
        _logger.info("="*80)
        
        # Load unified class mapping
        unified_class_map = self.load_class_map(self.args.stomach_class_map)
        
        _logger.info("\n[Stage 1] Localization Model")
        self.localization_model = self.load_model(self.args.localization_checkpoint, 3)
        
        _logger.info("\n[Stage 2] Specialized Disease Models")
        for location in ['stomach', 'esophagus', 'duodenum']:
            checkpoint = getattr(self.args, f'{location}_checkpoint', None)
            
            if not checkpoint:
                continue
            
            # Extract location-specific classes from unified map
            self.class_maps[location] = self.extract_location_classes(unified_class_map, location)
            self.specialized_models[location] = self.load_model(checkpoint, len(self.class_maps[location]))
            _logger.info(f"  • {location:12s} ({len(self.class_maps[location])} classes)")
        
        _logger.info("\n✓ All models loaded successfully\n")
    
    def setup_transforms(self):
        """Setup image transforms matching validate.py preprocessing.

        validate.py uses create_loader(**data_config) which applies:
          Resize(scale_size, bicubic) → CenterCrop(img_size)
        where scale_size = floor(img_size / crop_pct).
        Replicating that here ensures Stage 2 disease models see the same
        pixel values as during their standalone evaluation.
        """
        model = create_model('vit_small_patch16_224', num_classes=3, pretrained=False)
        config = resolve_data_config({}, model=model)
        img_size = config['input_size'][1]
        crop_pct = config.get('crop_pct', 0.9)
        scale_size = int(math.floor(img_size / crop_pct))
        self.transform = transforms.Compose([
            transforms.Resize(scale_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=config['mean'], std=config['std'])
        ])
    
    def load_images_from_directory(self) -> Dict[str, List[Tuple[str, str, int]]]:
        """
        Load images from unified test directory
        Expects folders named: location_disease (e.g., stomach_normal, esophagus_cancer)
        Returns: Dict mapping locations to list of (image_path, disease_name, disease_class_idx) tuples
        """
        test_dir = os.path.join(self.args.data_dir, 'test')
        if not os.path.isdir(test_dir):
            raise FileNotFoundError(f"Test directory not found: {test_dir}")
        
        location_data = defaultdict(list)
        
        for folder in sorted(os.listdir(test_dir)):
            folder_path = os.path.join(test_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            
            # Parse folder name: location_disease format
            parts = folder.split('_', 1)
            if len(parts) != 2:
                _logger.warning(f"Skipping folder with unexpected format: {folder}")
                continue
            
            location, disease_name = parts
            if location not in LOCATION_CLASSES:
                _logger.warning(f"Unknown location in folder: {folder}")
                continue
            
            # Collect images from this folder
            for img_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_name)
                if os.path.isfile(img_path) and img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    location_data[location].append((img_path, disease_name))
        
        return dict(location_data)
    
    @torch.no_grad()
    def predict_location(self, images):
        """Predict location using localization model"""
        images = images.to(self.device)
        outputs = self.localization_model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = probs.argmax(dim=1)
        return preds.cpu().numpy(), probs.cpu().numpy()
    
    @torch.no_grad()
    def predict_disease(self, location, images):
        """Predict disease for specific location using location-aware model"""
        if location not in self.specialized_models:
            raise ValueError(f"No model for location: {location}")

        model = self.specialized_models[location]
        images = images.to(self.device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = probs.argmax(dim=1)
        return preds.cpu().numpy(), probs.cpu().numpy()

    @torch.no_grad()
    def predict_location_batched(self, images, batch_size):
        """Predict location in batches to avoid GPU OOM on large test sets."""
        all_preds, all_probs = [], []
        for start in range(0, len(images), batch_size):
            preds, probs = self.predict_location(images[start:start + batch_size])
            all_preds.append(preds)
            all_probs.append(probs)
        return np.concatenate(all_preds), np.concatenate(all_probs)

    @torch.no_grad()
    def predict_disease_batched(self, location, images, batch_size):
        """Predict disease in batches to avoid GPU OOM on large location groups."""
        all_preds, all_probs = [], []
        for start in range(0, len(images), batch_size):
            preds, probs = self.predict_disease(location, images[start:start + batch_size])
            all_preds.append(preds)
            all_probs.append(probs)
        return np.concatenate(all_preds), np.concatenate(all_probs)

    def evaluate(self):
        """Run complete two-stage evaluation"""
        _logger.info("\n" + "="*80)
        _logger.info("LOADING TEST DATA")
        _logger.info("="*80)
        
        # Build global disease index mapping
        local_to_global, global_to_name = self.build_global_disease_map()
        
        # Load images from directory
        location_data = self.load_images_from_directory()
        
        # Collect all data
        all_images = []
        all_image_paths = []
        gt_locations = []
        gt_diseases_global = []  # Global unified disease indices
        gt_diseases_local = []   # Store local indices and location for reference
        gt_locations_for_images = []  # Store location for each image
        
        for location, image_list in location_data.items():
            _logger.info(f"[{location:10s}] {len(image_list):5d} images")
            
            for img_path, disease_name in image_list:
                try:
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = self.transform(img)
                    
                    all_images.append(img_tensor)
                    all_image_paths.append(img_path)
                    gt_locations.append(LOCATION_CLASSES[location])
                    gt_locations_for_images.append(location)
                    
                    # Map disease name to local class index using location-specific class map
                    disease_idx_local = None
                    for idx, class_name in self.class_maps[location].items():
                        if class_name == disease_name:
                            disease_idx_local = idx
                            break
                    
                    if disease_idx_local is None:
                        _logger.warning(f"Disease '{disease_name}' not found in {location} class map")
                        disease_idx_local = 0
                    
                    # Convert to global index
                    disease_idx_global = self.convert_to_global_disease_idx(location, disease_idx_local, local_to_global)
                    gt_diseases_global.append(disease_idx_global)
                    gt_diseases_local.append((location, disease_idx_local))
                except Exception as e:
                    _logger.warning(f"Failed to load {img_path}: {e}")
        
        all_images = torch.stack(all_images)
        gt_locations = np.array(gt_locations)
        gt_diseases_global = np.array(gt_diseases_global)
        
        _logger.info(f"\nTotal images loaded: {len(all_images)}")
        _logger.info(f"Location distribution: {np.bincount(gt_locations)}")
        
        # STAGE 1: Predict locations
        _logger.info("\n" + "="*80)
        _logger.info("STAGE 1: LOCATION PREDICTION")
        _logger.info("="*80)
        
        pred_locations, loc_probs = self.predict_location_batched(all_images, self.args.batch_size)

        loc_accuracy = accuracy_score(gt_locations, pred_locations)
        loc_precision = precision_score(gt_locations, pred_locations, average='macro', zero_division=0)
        loc_recall = recall_score(gt_locations, pred_locations, average='macro', zero_division=0)
        loc_f1 = f1_score(gt_locations, pred_locations, average='macro', zero_division=0)

        loc_auc_roc = calculate_auc_roc_scores(gt_locations, loc_probs, 3).get('auc', 0.0)
        loc_auc_pr = calculate_auc_pr_scores(gt_locations, loc_probs, 3).get('auc_macro', 0.0)
        loc_calibration = get_calibration_metrics(gt_locations, loc_probs, n_bins=10)

        _logger.info(f"Accuracy:  {loc_accuracy:.4f}")
        _logger.info(f"Precision: {loc_precision:.4f}")
        _logger.info(f"Recall:    {loc_recall:.4f}")
        _logger.info(f"F1-Score:  {loc_f1:.4f}")
        _logger.info(f"AUC-ROC:   {loc_auc_roc:.4f}")
        _logger.info(f"AUC-PR:    {loc_auc_pr:.4f}")
        _logger.info(f"ECE:       {loc_calibration['ece']:.4f}")
        
        # STAGE 2: Predict diseases using PREDICTED locations (cascading)
        _logger.info("\n" + "="*80)
        _logger.info("STAGE 2: DISEASE PREDICTION (Using Predicted Locations)")
        _logger.info("="*80)
        
        n_global_classes = len(local_to_global)
        pred_diseases_global = np.full(len(all_images), -1, dtype=int)
        pred_locations_for_diseases = [''] * len(all_images)
        # Build 15-class probability matrix: local probs mapped to their global column
        disease_probs_global = np.zeros((len(all_images), n_global_classes), dtype=np.float32)

        # Group sample indices by predicted location for batched inference
        location_groups = defaultdict(list)
        for i, pred_loc_idx in enumerate(pred_locations):
            location_groups[LOCATION_NAMES[int(pred_loc_idx)]].append(i)

        for pred_location, indices in location_groups.items():
            if pred_location not in self.specialized_models:
                continue
            batch_images = all_images[indices]
            local_preds, local_probs = self.predict_disease_batched(pred_location, batch_images, self.args.batch_size)
            n_local = len(self.class_maps[pred_location])

            for j, orig_idx in enumerate(indices):
                local_idx = int(local_preds[j])
                global_idx = self.convert_to_global_disease_idx(pred_location, local_idx, local_to_global)
                pred_diseases_global[orig_idx] = global_idx
                pred_locations_for_diseases[orig_idx] = pred_location
                for local_k in range(n_local):
                    g_idx = self.convert_to_global_disease_idx(pred_location, local_k, local_to_global)
                    if g_idx >= 0:
                        disease_probs_global[orig_idx, g_idx] = local_probs[j, local_k]

        disease_accuracy = accuracy_score(gt_diseases_global, pred_diseases_global)
        disease_precision = precision_score(gt_diseases_global, pred_diseases_global, average='macro', zero_division=0)
        disease_recall = recall_score(gt_diseases_global, pred_diseases_global, average='macro', zero_division=0)
        disease_f1 = f1_score(gt_diseases_global, pred_diseases_global, average='macro', zero_division=0)

        disease_auc_roc = calculate_auc_roc_scores(gt_diseases_global, disease_probs_global, n_global_classes).get('auc', 0.0)
        disease_auc_pr = calculate_auc_pr_scores(gt_diseases_global, disease_probs_global, n_global_classes).get('auc_macro', 0.0)
        disease_calibration = get_calibration_metrics(gt_diseases_global, disease_probs_global, n_bins=10)

        _logger.info(f"Accuracy:  {disease_accuracy:.4f}")
        _logger.info(f"Precision: {disease_precision:.4f}")
        _logger.info(f"Recall:    {disease_recall:.4f}")
        _logger.info(f"F1-Score:  {disease_f1:.4f}")
        _logger.info(f"AUC-ROC:   {disease_auc_roc:.4f}")
        _logger.info(f"AUC-PR:    {disease_auc_pr:.4f}")
        _logger.info(f"ECE:       {disease_calibration['ece']:.4f}")
        
        # Compute all metrics
        _logger.info("\n" + "="*80)
        _logger.info("GENERATING VISUALIZATIONS")
        _logger.info("="*80)
        
        os.makedirs(self.args.results_dir, exist_ok=True)
        
        # Confusion matrices
        loc_cm = confusion_matrix(gt_locations, pred_locations)
        plot_confusion_matrix_detailed(
            loc_cm, 
            list(LOCATION_NAMES.values()),
            os.path.join(self.args.results_dir, 'stage1_localization_confusion_matrix.png')
        )
        _logger.info("✓ Stage 1 confusion matrix saved")
        
        # Get all unique disease class indices (global)
        unique_disease_indices_global = sorted(set(gt_diseases_global) | set(pred_diseases_global))
        disease_cm = confusion_matrix(gt_diseases_global, pred_diseases_global, labels=unique_disease_indices_global)
        
        # Map global indices to class names
        disease_class_names = [global_to_name[idx] for idx in unique_disease_indices_global]
        
        plot_confusion_matrix_detailed(
            disease_cm,
            disease_class_names,
            os.path.join(self.args.results_dir, 'stage2_disease_confusion_matrix.png')
        )
        _logger.info("✓ Stage 2 confusion matrix saved")

        # Calibration curves
        plot_calibration_curve(
            gt_locations, loc_probs,
            save_path=os.path.join(self.args.results_dir, 'stage1_localization_calibration.png'),
            title="Stage 1: Localization Calibration"
        )
        _logger.info("✓ Stage 1 calibration curve saved")

        plot_calibration_curve(
            gt_diseases_global, disease_probs_global,
            save_path=os.path.join(self.args.results_dir, 'stage2_disease_calibration.png'),
            title="Stage 2: Disease Classification Calibration"
        )
        _logger.info("✓ Stage 2 calibration curve saved")

        # Clinical error reports
        generate_clinical_error_report(
            gt_locations, pred_locations,
            list(LOCATION_NAMES.values()),
            output_path=os.path.join(self.args.results_dir, 'stage1_clinical_error_report.txt')
        )
        _logger.info("✓ Stage 1 clinical error report saved")

        generate_clinical_error_report(
            gt_diseases_global, pred_diseases_global,
            disease_class_names,
            output_path=os.path.join(self.args.results_dir, 'stage2_clinical_error_report.txt')
        )
        _logger.info("✓ Stage 2 clinical error report saved")

        # Explainability visualizations
        if self.args.compute_explainability and is_vision_transformer(self.localization_model):
            _logger.info("Generating attention rollout visualizations...")
            explain_dir = os.path.join(self.args.results_dir, 'explainability')
            os.makedirs(explain_dir, exist_ok=True)
            
            sample_indices = np.random.choice(
                len(all_images), 
                min(self.args.explainability_samples, len(all_images)), 
                replace=False
            )
            sample_images = all_images[sample_indices]
            
            analyze_attention_rollout_batch(
                self.localization_model,
                sample_images,
                pred_locations[sample_indices],
                loc_probs[sample_indices],
                LOCATION_NAMES,
                explain_dir,
                targets=gt_locations[sample_indices]
            )
            _logger.info(f"✓ Saved {len(sample_indices)} explainability visualizations")
        
        # Prepare results
        results = {
            'stage1_localization': {
                'accuracy': float(loc_accuracy),
                'precision_macro': float(loc_precision),
                'recall_macro': float(loc_recall),
                'f1_macro': float(loc_f1),
                'auc_roc': float(loc_auc_roc),
                'auc_pr': float(loc_auc_pr),
                'ece': float(loc_calibration['ece']),
                'mce': float(loc_calibration['mce']),
                'brier_score': float(loc_calibration['brier_score']),
                'confusion_matrix': loc_cm.tolist(),
            },
            'stage2_disease': {
                'accuracy': float(disease_accuracy),
                'precision_macro': float(disease_precision),
                'recall_macro': float(disease_recall),
                'f1_macro': float(disease_f1),
                'auc_roc': float(disease_auc_roc),
                'auc_pr': float(disease_auc_pr),
                'ece': float(disease_calibration['ece']),
                'mce': float(disease_calibration['mce']),
                'brier_score': float(disease_calibration['brier_score']),
                'confusion_matrix': disease_cm.tolist(),
                'disease_class_names': disease_class_names,
            },
            'summary': {
                'total_samples': len(all_images),
                'localization_accuracy': float(loc_accuracy),
                'disease_accuracy': float(disease_accuracy),
                'cascading_accuracy': float(np.mean(
                    (pred_locations == gt_locations) & (pred_diseases_global == gt_diseases_global)
                )),
                'location_distribution': {
                    location: int(count) for location, count in zip(
                        LOCATION_NAMES.values(), 
                        np.bincount(gt_locations)
                    )
                },
                'disease_distribution': {
                    disease_class_names[i]: int(np.sum(gt_diseases_global == unique_disease_indices_global[i]))
                    for i in range(len(unique_disease_indices_global))
                }
            }
        }
        
        return results
    
    def save_results(self, results):
        """Save results to JSON and text report"""
        os.makedirs(self.args.results_dir, exist_ok=True)
        
        # JSON metrics
        json_path = os.path.join(self.args.results_dir, 'two_stage_evaluation_metrics.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        _logger.info(f"\n✓ Metrics saved to: {json_path}")
        
        # Text report
        report_path = os.path.join(self.args.results_dir, 'two_stage_evaluation_report.txt')
        with open(report_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("TWO-STAGE CASCADING EVALUATION REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write("STAGE 1: LOCALIZATION (stomach/esophagus/duodenum)\n")
            f.write("-"*80 + "\n")
            for key, val in results['stage1_localization'].items():
                if key != 'confusion_matrix':
                    f.write(f"  {key:20s}: {val:.4f}\n" if isinstance(val, float) else f"  {key:20s}: {val}\n")
            
            f.write("\nSTAGE 2: DISEASE CLASSIFICATION (Using Predicted Locations)\n")
            f.write("-"*80 + "\n")
            for key, val in results['stage2_disease'].items():
                if key not in ['confusion_matrix', 'disease_classes']:
                    f.write(f"  {key:20s}: {val:.4f}\n" if isinstance(val, float) else f"  {key:20s}: {val}\n")
            f.write(f"  Disease classes   : {', '.join(results['stage2_disease']['disease_class_names'])}\n")
            
            f.write("\nSUMMARY\n")
            f.write("-"*80 + "\n")
            for key, val in results['summary'].items():
                if not isinstance(val, dict):
                    f.write(f"  {key:20s}: {val}\n")
            
            f.write("\nLocation Distribution (Ground Truth)\n")
            for location, count in results['summary']['location_distribution'].items():
                f.write(f"  {location:15s}: {count}\n")
            
            f.write("\nDisease Distribution (Ground Truth)\n")
            for disease, count in results['summary']['disease_distribution'].items():
                f.write(f"  {disease:15s}: {count}\n")
        
        _logger.info(f"✓ Report saved to: {report_path}")


def setup_logging(results_dir):
    """Setup logging"""
    os.makedirs(results_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(os.path.join(results_dir, 'evaluation.log')),
            logging.StreamHandler()
        ]
    )


def main():
    parser = argparse.ArgumentParser(description='Two-Stage Cascading Model Evaluation')
    
    # Localization model
    parser.add_argument('--localization-checkpoint', type=str, required=True,
                        help='Path to localization model checkpoint')
    
    # Specialized disease models
    parser.add_argument('--stomach-checkpoint', type=str, required=True)
    parser.add_argument('--stomach-class-map', type=str, required=True)
    parser.add_argument('--esophagus-checkpoint', type=str, required=True)
    parser.add_argument('--esophagus-class-map', type=str, required=True)
    parser.add_argument('--duodenum-checkpoint', type=str, required=True)
    parser.add_argument('--duodenum-class-map', type=str, required=True)
    
    # Data and output
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Root data directory (should contain test/ subdirectory)')
    parser.add_argument('--results-dir', type=str, default='./two_stage_results',
                        help='Directory to save results')
    
    # Inference options
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    
    # Explainability
    parser.add_argument('--compute-explainability', action='store_true', default=False)
    parser.add_argument('--explainability-samples', type=int, default=10)
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(args.results_dir)
    
    _logger.info("\n" + "╔" + "="*78 + "╗")
    _logger.info("║" + " "*15 + "TWO-STAGE CASCADING EVALUATION PIPELINE" + " "*25 + "║")
    _logger.info("╚" + "="*78 + "╝")
    
    # Run evaluation
    evaluator = TwoStageCascadeEvaluator(args)
    evaluator.setup_models()
    evaluator.setup_transforms()
    results = evaluator.evaluate()
    evaluator.save_results(results)
    
    _logger.info("\n✓ EVALUATION COMPLETE\n")


if __name__ == '__main__':
    main()
