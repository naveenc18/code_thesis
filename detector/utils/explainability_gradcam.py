"""
Explainability Module: Grad-CAM and Attention Visualization
Generates Class Activation Maps to visualize what regions the model focuses on.

Components:
- Grad-CAM (Gradient-weighted Class Activation Mapping)
- Layer selection for different architectures
- Heatmap generation and overlay on original images
- Attention analysis across dataset
"""

import logging
import os
from typing import Dict, List, Tuple, Optional, Callable
import warnings

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.nn import functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

_logger = logging.getLogger(__name__)


class GradCAM:
    """
    Grad-CAM implementation for generating class activation maps.
    Works with any CNN architecture that has a identifiable feature extraction layer.
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        device: torch.device = torch.device('cuda'),
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: PyTorch model
            target_layer: Layer to compute gradients for (if None, auto-selects last conv layer)
            device: Device to compute on
        """
        self.model = model
        self.device = device
        self.target_layer = target_layer or self._find_target_layer(model)
        
        if self.target_layer is None:
            raise ValueError("Could not find convolutional layer for Grad-CAM")
        
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _find_target_layer(self, model: nn.Module) -> Optional[nn.Module]:
        """Auto-detect the last convolutional layer in the model."""
        conv_layers = []
        
        def find_conv_layers(module):
            for m in module.modules():
                if isinstance(m, (nn.Conv2d, nn.Sequential)):
                    conv_layers.append(m)
        
        find_conv_layers(model)
        
        if conv_layers:
            # Try to return the last Conv2d layer
            for layer in reversed(conv_layers):
                if isinstance(layer, nn.Conv2d):
                    return layer
            # Fallback: return last layer even if Sequential
            return conv_layers[-1]
        
        return None
    
    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W) or (C, H, W)
            target_class: Target class for CAM (if None, uses predicted class)
            
        Returns:
            CAM heatmap (H, W) normalized to [0, 1]
        """
        # Ensure batch dimension
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        
        batch_size = input_tensor.shape[0]
        input_tensor = input_tensor.to(self.device)
        
        # Forward pass
        self.model.eval()
        with torch.enable_grad():
            input_tensor.requires_grad_(True)
            output = self.model(input_tensor)
            
            # Determine target class
            if target_class is None:
                target_class = output.argmax(dim=1)[0].item()
            
            # Backward pass
            target_score = output[0, target_class]
            self.model.zero_grad()
            target_score.backward()
        
        # Compute Grad-CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Channel-wise weights (average gradient)
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted activation sum
        cam = torch.sum(weights.view(-1, 1, 1) * activations, dim=0)  # (H, W)
        
        # ReLU to keep only positive contributions
        cam = F.relu(cam)
        
        # Normalize
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
        
        return cam.cpu().numpy()


def generate_heatmap_overlay(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.4,
    colormap: str = 'jet',
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original image.
    
    Args:
        image: Original image (H, W, 3) in RGB, values [0, 255]
        cam: CAM heatmap (H, W), normalized to [0, 1]
        alpha: Overlay transparency (0-1)
        colormap: Matplotlib colormap name
        
    Returns:
        Overlaid image (H, W, 3) in RGB, values [0, 255]
    """
    # Resize CAM to match image size if needed
    if cam.shape != image.shape[:2]:
        cam = cv2.resize(cam, (image.shape[1], image.shape[0]))
    
    # Normalize CAM to [0, 1] range
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    
    # Apply colormap
    cmap = cm.get_cmap(colormap)
    cam_colored = cmap(cam)[:, :, :3]  # (H, W, 3), values [0, 1]
    cam_colored = (cam_colored * 255).astype(np.uint8)
    
    # Blend with original image
    overlay = cv2.addWeighted(image, 1 - alpha, cam_colored, alpha, 0)
    
    return overlay


def save_gradcam_visualization(
    image: np.ndarray,
    cam: np.ndarray,
    output_path: str,
    predicted_class: str = '',
    true_class: str = '',
    confidence: float = 0.0,
    title: str = 'Grad-CAM Visualization',
) -> None:
    """
    Save Grad-CAM visualization with original, heatmap, and overlay.
    
    Args:
        image: Original image (H, W, 3) in RGB, [0, 255]
        cam: CAM heatmap (H, W), [0, 1]
        output_path: Path to save visualization
        predicted_class: Predicted class name
        true_class: True class name
        confidence: Model confidence
        title: Title for the figure
    """
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image.astype(np.uint8))
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Heatmap only
    im = axes[1].imshow(cam, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], label='Activation')
    
    # Overlay
    overlay = generate_heatmap_overlay(image, cam)
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    # Add classification info if available
    if predicted_class or true_class:
        info_text = []
        if true_class:
            info_text.append(f"True: {true_class}")
        if predicted_class:
            conf_str = f" ({confidence:.2%})" if confidence > 0 else ""
            info_text.append(f"Pred: {predicted_class}{conf_str}")
        fig.suptitle('\n'.join(info_text), fontsize=12)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()


def tensor_to_numpy(tensor: torch.Tensor, denormalize: bool = True) -> np.ndarray:
    """
    Convert PyTorch tensor to numpy image array.
    
    Args:
        tensor: Tensor (3, H, W) normalized with ImageNet stats or raw [0,1]
        denormalize: Whether to denormalize from ImageNet stats
        
    Returns:
        Image array (H, W, 3) with values [0, 255]
    """
    # Detach and move to CPU
    img = tensor.detach().cpu()
    
    # Remove batch dimension if present
    if img.dim() == 4:
        img = img[0]
    
    # Denormalize if needed (ImageNet stats)
    if denormalize:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img * std + mean
    
    # Convert to numpy
    img = img.permute(1, 2, 0).numpy()  # (H, W, 3)
    
    # Clip and scale to [0, 255]
    img = np.clip(img, 0, 1) * 255
    
    return img.astype(np.uint8)


def analyze_gradcam_batch(
    model: nn.Module,
    images: torch.Tensor,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_names: Dict[int, str],
    output_dir: str,
    num_samples: int = 10,
    device: torch.device = torch.device('cuda'),
) -> Dict:
    """
    Generate Grad-CAM visualizations for a batch of images.
    Selects diverse samples for visualization (correct, incorrect, confident, uncertain).
    
    Args:
        model: PyTorch model
        images: Input tensors batch (B, 3, H, W) or batch of PIL images
        predictions: Predicted class indices (B,)
        probabilities: Class probabilities (B, C)
        class_names: Dict mapping class index to name
        output_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        device: Device to compute on
        
    Returns:
        Dict with analysis results and visualization paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    _logger.info(f"Generating Grad-CAM visualizations for {num_samples} samples...")
    
    # Initialize Grad-CAM
    try:
        gradcam = GradCAM(model, device=device)
    except Exception as e:
        _logger.error(f"Failed to initialize Grad-CAM: {e}")
        return {'error': str(e), 'visualization_count': 0}
    
    # Select samples to visualize
    batch_size = len(predictions) if isinstance(predictions, np.ndarray) else predictions.shape[0]
    num_samples = min(num_samples, batch_size)
    
    # Strategy: mix of correct, incorrect, high-confidence, low-confidence
    confidences = probabilities.max(axis=1)
    
    selected_indices = []
    
    # Add some high-confidence predictions
    high_conf_idx = np.argsort(-confidences)[:max(1, num_samples // 4)]
    selected_indices.extend(high_conf_idx)
    
    # Add some low-confidence predictions
    low_conf_idx = np.argsort(confidences)[:max(1, num_samples // 4)]
    selected_indices.extend(low_conf_idx)
    
    # Fill rest with random samples
    remaining = num_samples - len(selected_indices)
    if remaining > 0:
        all_idx = np.arange(batch_size)
        random_idx = np.random.choice(all_idx, size=remaining, replace=False)
        selected_indices.extend(random_idx)
    
    selected_indices = list(set(selected_indices))[:num_samples]
    
    visualization_paths = []
    analysis = {
        'total_samples_analyzed': len(selected_indices),
        'visualizations': [],
    }
    
    model.eval()
    # Don't use inference_mode() here - Grad-CAM needs gradients!
    # Use no_grad() only for forward pass, let gradients flow for backward
    
    for idx in selected_indices:
        try:
            # Get image
            if isinstance(images, torch.Tensor):
                img_tensor = images[idx]
            else:
                continue  # Skip if not tensor
            
            # Ensure tensor is on device and requires grad for Grad-CAM
            img_tensor = img_tensor.to(device).unsqueeze(0) if img_tensor.dim() == 3 else img_tensor.to(device)
            img_tensor.requires_grad_(True)  # Enable gradients for Grad-CAM
            
            # Generate CAM
            cam = gradcam.generate_cam(img_tensor, target_class=int(predictions[idx]))
            
            # Convert image to numpy
            img_numpy = tensor_to_numpy(img_tensor.detach(), denormalize=True)
            
            # Get class information
            pred_class = int(predictions[idx])
            pred_name = class_names.get(pred_class, f"Class {pred_class}")
            confidence = float(probabilities[idx, pred_class])
            
            # Save visualization
            output_path = os.path.join(output_dir, f"gradcam_sample_{idx:05d}.png")
            save_gradcam_visualization(
                image=img_numpy,
                cam=cam,
                output_path=output_path,
                predicted_class=pred_name,
                confidence=confidence,
                title=f"Grad-CAM: {pred_name} ({confidence:.1%})",
            )
            
            visualization_paths.append(output_path)
            analysis['visualizations'].append({
                'sample_idx': idx,
                'predicted_class': pred_name,
                'confidence': round(confidence, 4),
                'output_path': output_path,
            })
            
            _logger.info(f"Saved Grad-CAM visualization {len(visualization_paths)}/{num_samples}")
            
        except Exception as e:
            _logger.warning(f"Failed to generate CAM for sample {idx}: {e}")
            continue
    
    analysis['total_visualizations_saved'] = len(visualization_paths)
    return analysis


def generate_gradcam_summary_report(
    analysis: Dict,
    output_path: str,
) -> None:
    """
    Generate text report summarizing Grad-CAM analysis.
    
    Args:
        analysis: Analysis dict from analyze_gradcam_batch
        output_path: Path to save report
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("GRAD-CAM EXPLAINABILITY ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total samples analyzed: {analysis.get('total_samples_analyzed', 0)}\n")
        f.write(f"Visualizations generated: {analysis.get('total_visualizations_saved', 0)}\n")
        
        if analysis.get('error'):
            f.write(f"\nError: {analysis['error']}\n")
            return
        
        f.write("\nVISUALIZATIONS\n")
        f.write("-" * 80 + "\n")
        
        for viz in analysis.get('visualizations', []):
            f.write(f"\nSample #{viz['sample_idx']}:\n")
            f.write(f"  Predicted class: {viz['predicted_class']}\n")
            f.write(f"  Confidence: {viz['confidence']:.2%}\n")
            f.write(f"  Output: {viz['output_path']}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("INTERPRETATION GUIDE\n")
        f.write("=" * 80 + "\n")
        f.write("""
The Grad-CAM heatmaps show which regions of the image the model focuses on when making
predictions. Warmer colors (red/yellow) indicate higher activation, suggesting the model
considers these regions important for the classification decision.

CLINICAL VALIDATION:
1. Do the heatmaps focus on clinically relevant regions?
   - For GI disease: inflammation, polyps, ulcers, varicosities
   - For organ identification: distinctive anatomical landmarks
   
2. Are there false positives that rely on non-clinical features?
   - Tool marks, blood smudges, lighting artifacts
   
3. Does the model show consistent attention patterns across similar cases?
   - Indicates generalizable feature learning

4. For high-confidence incorrect predictions:
   - Does the model focus on plausible but misleading features?
   - May indicate need for more training data on edge cases

NEXT STEPS:
- Review visualizations for clinical validity
- Document any systematic attention failures
- Use insights to guide data augmentation or model refinement
        """)
    
    _logger.info(f"Grad-CAM summary report saved to {output_path}")


class AttentionAnalyzer:
    """Analyze patterns in model attention across dataset."""
    
    @staticmethod
    def analyze_attention_by_class(
        attention_maps: Dict[int, List[np.ndarray]],
        class_names: Dict[int, str],
    ) -> Dict:
        """
        Analyze attention patterns grouped by class.
        
        Args:
            attention_maps: Dict mapping class_id -> list of attention maps
            class_names: Dict mapping class_id -> class_name
            
        Returns:
            Analysis dict with attention statistics per class
        """
        analysis = {}
        
        for class_id, maps in attention_maps.items():
            if len(maps) == 0:
                continue
            
            maps_array = np.stack(maps)  # (N, H, W)
            
            analysis[class_names.get(class_id, f"Class {class_id}")] = {
                'num_samples': len(maps),
                'mean_activation': float(np.mean(maps_array)),
                'std_activation': float(np.std(maps_array)),
                'max_activation': float(np.max(maps_array)),
                'focal_energy': float(np.sum(maps_array ** 2) / len(maps)),  # Measure of attention concentration
            }
        
        return analysis


def plot_attention_statistics(
    attention_analysis: Dict,
    output_path: str,
) -> None:
    """
    Plot attention statistics across classes.
    
    Args:
        attention_analysis: Analysis dict from AttentionAnalyzer
        output_path: Path to save figure
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    classes = list(attention_analysis.keys())
    mean_activations = [attention_analysis[c]['mean_activation'] for c in classes]
    focal_energies = [attention_analysis[c]['focal_energy'] for c in classes]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Mean activation per class
    axes[0].barh(classes, mean_activations, color='steelblue')
    axes[0].set_xlabel('Mean Activation')
    axes[0].set_title('Average Attention Intensity by Class')
    axes[0].grid(axis='x', alpha=0.3)
    
    # Focal energy (concentration) per class
    axes[1].barh(classes, focal_energies, color='coral')
    axes[1].set_xlabel('Focal Energy')
    axes[1].set_title('Attention Concentration by Class\n(Higher = More Focused)')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    
    _logger.info(f"Attention statistics plot saved to {output_path}")


# ============================================================================
# ATTENTION ROLLOUT FOR VISION TRANSFORMERS
# ============================================================================

def _unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DataParallel / DistributedDataParallel for hooks and layer lookup."""
    while hasattr(model, 'module'):
        model = model.module
    return model


def _is_timm_attention_module(module: nn.Module) -> bool:
    """timm VisionTransformer blocks use timm.layers.attention.Attention."""
    return (
        type(module).__name__ == 'Attention'
        and hasattr(module, 'qkv')
        and hasattr(module, 'num_heads')
    )


def _compute_timm_attention_weights(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Recompute attention probabilities from timm Attention input (matches non-fused path).
    Returns tensor of shape (batch, num_heads, seq_len, seq_len).
    """
    b, n, _ = x.shape
    qkv = module.qkv(x).reshape(b, n, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
    q, k, _v = qkv.unbind(0)
    if hasattr(module, 'q_norm') and hasattr(module, 'k_norm'):
        q, k = module.q_norm(q), module.k_norm(k)
    scale = getattr(module, 'scale', None)
    if scale is None:
        scale = module.head_dim ** -0.5
    q = q * scale
    attn = q @ k.transpose(-2, -1)
    attn = attn.softmax(dim=-1)
    return attn


class AttentionRollout:
    """
    Attention Rollout for Vision Transformers (ViT).
    Extracts and visualizes attention maps from transformer layers.
    
    Based on: "Attention is Not Only a Weight: Analyzing Transformers with Vector Norms"
    https://arxiv.org/abs/1908.05033
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device = torch.device('cuda'),
        attention_layers: Optional[List[str]] = None,
    ):
        """
        Initialize Attention Rollout.
        
        Args:
            model: ViT or transformer model
            device: Device to compute on
            attention_layers: List of layer names to extract attention from.
                            If None, auto-detects attention blocks.
        """
        self.model = _unwrap_model(model)
        self.device = device
        self.attention_layers = attention_layers or self._find_attention_layers(self.model)
        
        if not self.attention_layers:
            raise ValueError("No attention layers found. Model might not be a Vision Transformer.")
        
        self.attention_maps = []
        self._register_hooks()
    
    def _find_attention_layers(self, model: nn.Module) -> List[str]:
        """Auto-detect attention layers (timm ViT blocks.*.attn or nn.MultiheadAttention)."""
        attention_layers = []
        model = _unwrap_model(model)

        for name, module in model.named_modules():
            if _is_timm_attention_module(module) and (name.endswith('.attn') or name == 'attn'):
                attention_layers.append(name)

        if not attention_layers:
            for name, module in model.named_modules():
                if isinstance(module, nn.MultiheadAttention):
                    attention_layers.append(name)

        return attention_layers

    def _make_timm_attention_hook(self, name: str):
        def hook(module, input, output):
            if not input or input[0] is None:
                return
            try:
                attn_weights = _compute_timm_attention_weights(module, input[0])
                self.attention_maps.append({
                    'layer': name,
                    'weights': attn_weights.detach().cpu(),
                })
            except Exception as e:
                _logger.warning(f"Could not extract attention from {name}: {e}")
        return hook

    def _make_mha_attention_hook(self, name: str):
        def hook(module, input, output):
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                attn_weights = output[1]
                if attn_weights.dim() == 4:
                    self.attention_maps.append({
                        'layer': name,
                        'weights': attn_weights.detach().cpu(),
                    })
        return hook

    def _register_hooks(self):
        """Register forward hooks on attention layers."""
        for name, module in self.model.named_modules():
            if name not in self.attention_layers:
                continue
            if _is_timm_attention_module(module):
                module.register_forward_hook(self._make_timm_attention_hook(name))
            elif isinstance(module, nn.MultiheadAttention):
                module.register_forward_hook(self._make_mha_attention_hook(name))
    
    def _rollout_attention(self, attention_maps: List[torch.Tensor]) -> np.ndarray:
        """
        Roll out attention weights through transformer layers.
        
        Args:
            attention_maps: List of attention weight tensors from each layer
                           Shape: (batch, num_heads, seq_len, seq_len)
        
        Returns:
            Rollout attention (seq_len, seq_len) for the first batch element
        """
        if not attention_maps:
            return np.eye(1)
        
        # Start with the last layer's attention
        rollout = attention_maps[-1][0]  # (num_heads, seq_len, seq_len)
        
        # Average over attention heads
        rollout = rollout.mean(dim=0)  # (seq_len, seq_len)
        
        # Roll back through earlier layers
        for i in range(len(attention_maps) - 2, -1, -1):
            attn = attention_maps[i][0]  # (num_heads, seq_len, seq_len)
            attn = attn.mean(dim=0)  # (seq_len, seq_len)
            
            # Matrix multiplication for rollout
            rollout = torch.matmul(attn, rollout)
        
        return rollout.detach().cpu().numpy()
    
    def generate_attention_map(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        image_size: Tuple[int, int] = (224, 224),
        patch_size: int = 16,
    ) -> np.ndarray:
        """
        Generate attention rollout visualization.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W) or (C, H, W)
            target_class: Target class (not used for attention rollout, but kept for API consistency)
            image_size: Original image size (H, W)
            patch_size: ViT patch size (default: 16 for ViT-base)
            
        Returns:
            Attention map (H, W) normalized to [0, 1]
        """
        # Ensure batch dimension
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        
        input_tensor = input_tensor.to(self.device)
        
        # Clear previous attention maps
        self.attention_maps = []
        
        # Forward pass
        self.model.eval()
        with torch.no_grad():
            _ = self.model(input_tensor)
        
        # Extract attention weights
        attention_weights = [m['weights'] for m in self.attention_maps]
        
        if not attention_weights:
            _logger.warning("No attention maps collected. Returning uniform attention.")
            # Return uniform attention map
            h, w = image_size
            return np.ones((h, w)) / (h * w)
        
        # Rollout attention
        rollout = self._rollout_attention(attention_weights)
        
        # Remove class token (first token)
        rollout = rollout[1:, 1:]  # (num_patches, num_patches)
        
        # Reshape to grid
        num_patches = rollout.shape[0]
        grid_size = int(np.sqrt(num_patches))
        
        if grid_size * grid_size != num_patches:
            _logger.warning(f"Num patches {num_patches} is not a perfect square. Approximating...")
            grid_size = int(np.sqrt(num_patches))
            # Pad if necessary
            padded = np.zeros((grid_size * grid_size, grid_size * grid_size))
            padded[:num_patches, :num_patches] = rollout[:num_patches, :num_patches]
            rollout = padded
        
        # Average across rows to get per-patch importance
        patch_importance = rollout.mean(axis=0)  # (num_patches,)
        attention_grid = patch_importance.reshape(grid_size, grid_size)  # (grid_size, grid_size)
        
        # Upsample to image size
        attention_map = cv2.resize(attention_grid, image_size, interpolation=cv2.INTER_LINEAR)
        
        # Normalize to [0, 1]
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
        
        return attention_map.astype(np.float32)


def save_attention_rollout_visualization(
    image: np.ndarray,
    attention_map: np.ndarray,
    output_path: str,
    predicted_class: str = '',
    confidence: float = 0.0,
    ground_truth_class: str = '',
    title: str = 'Attention Rollout Visualization',
) -> None:
    """
    Save Attention Rollout visualization with original, heatmap, and overlay.
    
    Args:
        image: Original image (H, W, 3) in RGB, [0, 255]
        attention_map: Attention map (H, W), [0, 1]
        output_path: Path to save visualization
        predicted_class: Predicted class name
        confidence: Model confidence
        ground_truth_class: Ground truth class name (for validation)
        title: Title for the figure
    """
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image.astype(np.uint8))
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Heatmap only
    im = axes[1].imshow(attention_map, cmap='viridis')
    axes[1].set_title('Attention Rollout')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], label='Attention Weight')
    
    # Overlay
    overlay = generate_heatmap_overlay(image, attention_map, alpha=0.5, colormap='viridis')
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    # Build title with predictions
    title_text = "Attention Rollout"
    if predicted_class:
        conf_str = f" ({confidence:.2%})" if confidence > 0 else ""
        title_text += f"\nPredicted: {predicted_class}{conf_str}"
    if ground_truth_class:
        title_text += f"\nGround Truth: {ground_truth_class}"
        if predicted_class and ground_truth_class != predicted_class:
            title_text += " ❌"
        elif predicted_class:
            title_text += " ✓"
    
    fig.suptitle(title_text, fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()


def analyze_attention_rollout_batch(
    model: nn.Module,
    images: torch.Tensor,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_names: Dict[int, str],
    output_dir: str,
    targets: np.ndarray = None,
    num_samples: int = 10,
    image_size: Tuple[int, int] = (224, 224),
    patch_size: int = 16,
    device: torch.device = torch.device('cuda'),
) -> Dict:
    """
    Generate Attention Rollout visualizations for ViT models.
    
    Args:
        model: Vision Transformer model
        images: Input tensors batch (B, 3, H, W)
        predictions: Predicted class indices (B,)
        probabilities: Class probabilities (B, C)
        class_names: Dict mapping class index to name
        output_dir: Directory to save visualizations
        targets: Ground truth class indices (B,) for comparison
        num_samples: Number of samples to visualize
        image_size: Input image size (H, W)
        patch_size: ViT patch size
        device: Device to compute on
        
    Returns:
        Dict with analysis results and visualization paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    _logger.info(f"Generating Attention Rollout visualizations for {num_samples} samples...")
    
    model = _unwrap_model(model)

    # Initialize Attention Rollout
    try:
        attention_rollout = AttentionRollout(model, device=device)
    except Exception as e:
        _logger.error(f"Failed to initialize Attention Rollout: {e}")
        return {'error': str(e), 'visualization_count': 0}
    
    # Select samples to visualize
    batch_size = len(predictions) if isinstance(predictions, np.ndarray) else predictions.shape[0]
    num_samples = min(num_samples, batch_size)
    
    # Strategy: mix of high-confidence and low-confidence
    confidences = probabilities.max(axis=1)
    
    selected_indices = []
    
    # Add some high-confidence predictions
    high_conf_idx = np.argsort(-confidences)[:max(1, num_samples // 2)]
    selected_indices.extend(high_conf_idx)
    
    # Add some low-confidence predictions
    low_conf_idx = np.argsort(confidences)[:max(1, num_samples // 2)]
    selected_indices.extend(low_conf_idx)
    
    selected_indices = list(set(selected_indices))[:num_samples]
    
    visualization_paths = []
    analysis = {
        'total_samples_analyzed': len(selected_indices),
        'visualizations': [],
        'model_info': {
            'image_size': image_size,
            'patch_size': patch_size,
            'num_patches': int((image_size[0] // patch_size) * (image_size[1] // patch_size)) + 1,  # +1 for class token
        }
    }
    
    model.eval()
    
    for idx in selected_indices:
        try:
            # Get image
            if isinstance(images, torch.Tensor):
                img_tensor = images[idx]
            else:
                continue  # Skip if not tensor
            
            # Ensure tensor is on device
            img_tensor = img_tensor.to(device).unsqueeze(0) if img_tensor.dim() == 3 else img_tensor.to(device)
            
            # Generate attention map
            with torch.no_grad():
                attention_map = attention_rollout.generate_attention_map(
                    img_tensor,
                    image_size=image_size,
                    patch_size=patch_size
                )
            
            # Convert image to numpy
            img_numpy = tensor_to_numpy(img_tensor.detach(), denormalize=True)
            
            # Get class information
            pred_class = int(predictions[idx])
            pred_name = class_names.get(pred_class, f"Class {pred_class}")
            confidence = float(probabilities[idx, pred_class])
            
            # Get ground truth information if available
            ground_truth_name = ''
            is_correct = None
            if targets is not None:
                gt_class = int(targets[idx])
                ground_truth_name = class_names.get(gt_class, f"Class {gt_class}")
                is_correct = (pred_class == gt_class)
            
            # Save visualization
            output_path = os.path.join(output_dir, f"attention_rollout_sample_{idx:05d}.png")
            save_attention_rollout_visualization(
                image=img_numpy,
                attention_map=attention_map,
                output_path=output_path,
                predicted_class=pred_name,
                confidence=confidence,
                ground_truth_class=ground_truth_name,
                title=f"Attention Rollout: {pred_name} ({confidence:.1%})",
            )
            
            visualization_paths.append(output_path)
            viz_info = {
                'sample_idx': idx,
                'predicted_class': pred_name,
                'confidence': round(confidence, 4),
                'output_path': output_path,
            }
            if targets is not None:
                viz_info['ground_truth_class'] = ground_truth_name
                viz_info['is_correct'] = is_correct
            analysis['visualizations'].append(viz_info)
            
            _logger.info(f"Saved Attention Rollout visualization {len(visualization_paths)}/{num_samples}")
            
        except Exception as e:
            _logger.warning(f"Failed to generate attention rollout for sample {idx}: {e}")
            continue
    
    analysis['total_visualizations_saved'] = len(visualization_paths)
    return analysis


def generate_attention_rollout_summary_report(
    analysis: Dict,
    output_path: str,
) -> None:
    """
    Generate text report summarizing Attention Rollout analysis.
    
    Args:
        analysis: Analysis dict from analyze_attention_rollout_batch
        output_path: Path to save report
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ATTENTION ROLLOUT EXPLAINABILITY ANALYSIS REPORT (Vision Transformer)\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total samples analyzed: {analysis.get('total_samples_analyzed', 0)}\n")
        f.write(f"Visualizations generated: {analysis.get('total_visualizations_saved', 0)}\n")
        
        if 'model_info' in analysis:
            info = analysis['model_info']
            f.write(f"Image size: {info.get('image_size', 'N/A')}\n")
            f.write(f"Patch size: {info.get('patch_size', 'N/A')}\n")
            f.write(f"Number of patches: {info.get('num_patches', 'N/A')}\n")
        
        if analysis.get('error'):
            f.write(f"\nError: {analysis['error']}\n")
            return
        
        f.write("\nVISUALIZATIONS\n")
        f.write("-" * 80 + "\n")
        
        for viz in analysis.get('visualizations', []):
            f.write(f"\nSample #{viz['sample_idx']}:\n")
            f.write(f"  Predicted class: {viz['predicted_class']}\n")
            f.write(f"  Confidence: {viz['confidence']:.2%}\n")
            if 'ground_truth_class' in viz:
                f.write(f"  Ground truth: {viz['ground_truth_class']}\n")
                status = "✓ CORRECT" if viz.get('is_correct') else "❌ INCORRECT"
                f.write(f"  Result: {status}\n")
            f.write(f"  Output: {viz['output_path']}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ATTENTION ROLLOUT INTERPRETATION GUIDE\n")
        f.write("=" * 80 + "\n")
        f.write("""
Attention Rollout visualizes how Vision Transformer layers aggregate spatial attention
across the image. It shows which image patches the model focuses on for classification.

KEY CONCEPTS:
1. Attention Rollout Process:
   - Extracts attention weights from each transformer layer
   - Rolls out attention through layers via matrix multiplication
   - Aggregates attention heads to get final attention map
   - Upsamples from patch-space to full image resolution

2. Color Interpretation:
   - Bright regions (yellow/white): High attention, important for prediction
   - Dark regions (purple/black): Low attention, less relevant
   - Uniform/blurry: Model attends broadly without clear focus

CLINICAL VALIDATION:
1. Interpretability Check:
   - Do attention maps highlight clinically relevant features?
   - For endoscopy: lesions, polyps, landmarks, organ walls
   - For tissue analysis: abnormalities, diagnostic features

2. Focus Quality:
   - Focused attention: Model has clear decision boundaries
   - Scattered attention: Model may be using spurious features
   - Missing regions: Potential blind spots in the model

3. Consistency Analysis:
   - Same conditions should show similar attention patterns
   - Indicates the model learned meaningful features
   - Helps identify failure modes

4. Comparison with Grad-CAM:
   - Attention Rollout: Naturally interpretable for transformers
   - Grad-CAM: For CNN models (ResNet, EfficientNet, etc.)
   - Use the appropriate explainability method for your model architecture

DIAGNOSTIC INSIGHTS:
- High-confidence correct predictions often show focused attention on true pathology
- Misclassifications may show attention on irrelevant or artifact regions
- Low-confidence predictions may show diffuse or conflicting attention patterns

NEXT STEPS:
- Review attention maps for clinical validity
- Identify systematic attention failures or biases
- Use insights to improve training data or model design
- Cross-validate with other explainability methods
        """)
    
    _logger.info(f"Attention Rollout summary report saved to {output_path}")


def is_vision_transformer(model: nn.Module) -> bool:
    """
    Check if the model is a Vision Transformer architecture.
    
    Args:
        model: PyTorch model
        
    Returns:
        True if model appears to be a ViT, False otherwise
    """
    model = _unwrap_model(model)
    model_name = model.__class__.__name__.lower()

    if any(name in model_name for name in ['vit', 'transformer', 'vision_transformer']):
        return True

    for _name, module in model.named_modules():
        if _is_timm_attention_module(module):
            return True

    return False
