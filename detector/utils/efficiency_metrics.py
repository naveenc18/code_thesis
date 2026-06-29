"""
Efficiency Metrics Module for Model Profiling
Computes FLOPs, parameters, inference time, memory footprint, and throughput.
Supports deployment feasibility analysis for clinical workstations.

Components:
- Parameter counting
- FLOPs calculation (using fvcore or thop)
- Inference time measurement (latency)
- Memory footprint (peak GPU/CPU memory)
- Throughput calculation
- Deployment feasibility report
"""

import logging
import time
from typing import Dict, Tuple, Optional, List
import json

import numpy as np
import torch
import torch.nn as nn

try:
    from fvcore.nn import FlopCounterMode
    HAS_FVCORE = True
except ImportError:
    HAS_FVCORE = False

try:
    from thop import profile, clever_format
    HAS_THOP = True
except ImportError:
    HAS_THOP = False

_logger = logging.getLogger(__name__)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters in model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_size(size_bytes: int) -> str:
    """Format bytes as human-readable string (B, KB, MB, GB)."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def calculate_flops(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    device: torch.device = torch.device('cuda'),
) -> Tuple[int, str]:
    """
    Calculate FLOPs for model inference.
    Uses fvcore if available, falls back to thop, then estimation if neither available.
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape (batch, channels, height, width)
        device: Device to compute on
        
    Returns:
        Tuple of (flops_count, formatted_string)
    """
    try:
        if HAS_FVCORE:
            try:
                dummy_input = torch.randn(input_shape, device=device)
                with FlopCounterMode(model) as flop_counter:
                    _ = model(dummy_input)
                flops = flop_counter.get_total_flops()
                return flops, format_flops(flops)
            except Exception as e:
                _logger.warning(f"fvcore FLOPs calculation failed: {e}, trying thop...")
        
        if HAS_THOP:
            try:
                dummy_input = torch.randn(input_shape, device=device)
                model_cpu = model.to('cpu') if device.type == 'cuda' else model
                dummy_input_cpu = dummy_input.to('cpu')
                flops, params = profile(model_cpu, inputs=(dummy_input_cpu,), verbose=False)
                return int(flops), clever_format([flops], "%.3f")[0]
            except Exception as e:
                _logger.warning(f"thop FLOPs calculation failed: {e}, using estimation...")
        
        # Fallback: estimate FLOPs based on model parameters and input size
        _logger.warning("Using estimated FLOPs calculation")
        total_params, _ = count_parameters(model)
        h, w = input_shape[2], input_shape[3]
        estimated_flops = total_params * h * w * 2  # Rough estimation
        return estimated_flops, format_flops(estimated_flops)
        
    except Exception as e:
        _logger.error(f"FLOPs calculation error: {e}")
        return 0, "0 FLOPs"


def format_flops(flops: int) -> str:
    """Format FLOPs as human-readable string (FLOPs, KFLOPs, GFLOPs, TFLOPs)."""
    if flops == 0:
        return "0 FLOPs"
    
    for unit, divisor in [('T', 1e12), ('G', 1e9), ('M', 1e6), ('K', 1e3)]:
        if flops >= divisor:
            return f"{flops / divisor:.3f} {unit}FLOPs"
    return f"{flops:.0f} FLOPs"


def measure_inference_time(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    device: torch.device = torch.device('cuda'),
    num_iterations: int = 100,
    warmup_iterations: int = 10,
) -> Dict[str, float]:
    """
    Measure inference time (latency) and throughput.
    
    Args:
        model: PyTorch model (should be in eval mode)
        input_shape: Input tensor shape (batch_size, channels, height, width)
        device: Device to compute on
        num_iterations: Number of iterations for averaging
        warmup_iterations: Number of warmup iterations before measuring
        
    Returns:
        Dict with keys: 'latency_mean_ms', 'latency_std_ms', 'throughput_imgs_per_sec'
    """
    model.eval()
    dummy_input = torch.randn(input_shape, device=device)
    batch_size = input_shape[0]
    
    # Warmup iterations
    with torch.inference_mode():
        for _ in range(warmup_iterations):
            _ = model(dummy_input)
    
    # Synchronize for CUDA
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    
    # Timing iterations
    times = []
    with torch.inference_mode():
        for _ in range(num_iterations):
            start = time.perf_counter()
            _ = model(dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to milliseconds
    
    times = np.array(times)
    latency_mean_ms = np.mean(times)
    latency_std_ms = np.std(times)
    throughput_imgs_per_sec = (batch_size * 1000.0) / latency_mean_ms
    
    return {
        'latency_mean_ms': float(latency_mean_ms),
        'latency_std_ms': float(latency_std_ms),
        'throughput_imgs_per_sec': float(throughput_imgs_per_sec),
    }


def measure_memory_footprint(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    device: torch.device = torch.device('cuda'),
) -> Dict[str, int]:
    """
    Measure memory footprint (peak memory usage during inference).
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape
        device: Device to compute on
        
    Returns:
        Dict with keys: 'model_weights_bytes', 'peak_memory_bytes'
    """
    # Model weights memory
    model_weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    
    # Peak memory during inference
    model.eval()
    dummy_input = torch.randn(input_shape, device=device)
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        
        with torch.inference_mode():
            _ = model(dummy_input)
        
        torch.cuda.synchronize(device)
        peak_memory_bytes = torch.cuda.max_memory_allocated(device)
    else:
        # CPU memory measurement (not as reliable, use weights as estimate)
        peak_memory_bytes = model_weights_bytes
    
    return {
        'model_weights_bytes': model_weights_bytes,
        'peak_memory_bytes': peak_memory_bytes,
    }


def generate_efficiency_report(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    device: torch.device = torch.device('cuda'),
    output_path: Optional[str] = None,
) -> Dict:
    """
    Generate comprehensive efficiency report including deployment feasibility analysis.
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape (batch_size, channels, height, width)
        device: Device to compute on
        output_path: Optional path to save JSON report
        
    Returns:
        Dict containing all efficiency metrics and deployment analysis
    """
    _logger.info("Generating efficiency metrics report...")
    
    # Basic parameters
    total_params, trainable_params = count_parameters(model)
    
    # FLOPs
    flops_count, flops_str = calculate_flops(model, input_shape, device)
    
    # Inference time
    timing_metrics = measure_inference_time(model, input_shape, device)
    
    # Memory footprint
    memory_metrics = measure_memory_footprint(model, input_shape, device)
    
    # Deployment analysis
    batch_size = input_shape[0]
    deployment_analysis = analyze_deployment_feasibility(
        total_params=total_params,
        model_weights_bytes=memory_metrics['model_weights_bytes'],
        peak_memory_bytes=memory_metrics['peak_memory_bytes'],
        throughput=timing_metrics['throughput_imgs_per_sec'],
        latency_ms=timing_metrics['latency_mean_ms'],
        batch_size=batch_size,
    )
    
    # Compile report
    report = {
        'parameters': {
            'total_parameters': int(total_params),
            'trainable_parameters': int(trainable_params),
            'frozen_parameters': int(total_params - trainable_params),
            'formatted': {
                'total': format_size(total_params * 4),  # Assuming float32
                'trainable': format_size(trainable_params * 4),
            }
        },
        'flops': {
            'total_flops': int(flops_count),
            'formatted': flops_str,
        },
        'inference_performance': {
            'batch_size': batch_size,
            'latency_ms_mean': round(timing_metrics['latency_mean_ms'], 3),
            'latency_ms_std': round(timing_metrics['latency_std_ms'], 3),
            'throughput_imgs_per_sec': round(timing_metrics['throughput_imgs_per_sec'], 1),
        },
        'memory': {
            'model_weights_bytes': int(memory_metrics['model_weights_bytes']),
            'peak_memory_bytes': int(memory_metrics['peak_memory_bytes']),
            'formatted': {
                'model_weights': format_size(memory_metrics['model_weights_bytes']),
                'peak_memory': format_size(memory_metrics['peak_memory_bytes']),
            }
        },
        'deployment_analysis': deployment_analysis,
    }
    
    # Save if path provided
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        _logger.info(f"Efficiency report saved to {output_path}")
    
    return report


def analyze_deployment_feasibility(
    total_params: int,
    model_weights_bytes: int,
    peak_memory_bytes: int,
    throughput: float,
    latency_ms: float,
    batch_size: int = 1,
) -> Dict:
    """
    Analyze deployment feasibility on clinical workstations.
    
    Typical clinical workstation specs:
    - GPU: NVIDIA T4 (16GB), RTX 2080 (11GB), or RTX 4000 (24GB)
    - CPU: Intel Xeon (32 cores), decent RAM (64-128GB)
    - Inference latency requirement: < 500ms per image (real-time acceptable)
    
    Args:
        total_params: Total model parameters
        model_weights_bytes: Size of model weights in bytes
        peak_memory_bytes: Peak GPU/CPU memory during inference
        throughput: Images per second throughput
        latency_ms: Inference latency in milliseconds
        batch_size: Batch size for inference
        
    Returns:
        Dict with deployment analysis and recommendations
    """
    # Common clinical workstation specs
    gpu_vram_options = {
        'T4': 16e9,  # 16GB
        'RTX_2080': 11e9,  # 11GB
        'RTX_4000': 24e9,  # 24GB
    }
    
    feasibility = {}
    
    # GPU memory check
    feasibility['gpu_memory'] = {}
    for gpu_name, gpu_mem in gpu_vram_options.items():
        fits = peak_memory_bytes < gpu_mem
        margin_gb = (gpu_mem - peak_memory_bytes) / 1e9 if fits else 0
        feasibility['gpu_memory'][gpu_name] = {
            'fits': fits,
            'peak_memory_gb': round(peak_memory_bytes / 1e9, 2),
            'gpu_vram_gb': round(gpu_mem / 1e9, 1),
            'memory_margin_gb': round(margin_gb, 2),
        }
    
    # Latency analysis (clinical requirement: < 500ms per image)
    real_time_threshold_ms = 500.0
    feasibility['latency'] = {
        'latency_ms': round(latency_ms, 2),
        'real_time_requirement_ms': real_time_threshold_ms,
        'meets_real_time': latency_ms < real_time_threshold_ms,
        'speedup_needed': max(1.0, latency_ms / real_time_threshold_ms),
    }
    
    # Throughput analysis (clinical requirement: 60-120 img/sec for batch processing)
    clinical_throughput_req = 60  # img/sec
    feasibility['throughput'] = {
        'throughput_imgs_per_sec': round(throughput, 1),
        'batch_size': batch_size,
        'imgs_per_minute': round(throughput * 60, 0),
        'meets_clinical_requirement': throughput >= clinical_throughput_req,
    }
    
    # Model size (should be < 500MB for convenient deployment)
    model_size_mb = model_weights_bytes / 1e6
    feasibility['model_size'] = {
        'model_size_mb': round(model_size_mb, 1),
        'convenient_deployment': model_size_mb < 500,
        'recommendation': 'Easily portable' if model_size_mb < 500 else 'Consider quantization',
    }
    
    # Overall feasibility score
    scores = {
        'gpu_fits': any(v['fits'] for v in feasibility['gpu_memory'].values()),
        'real_time': feasibility['latency']['meets_real_time'],
        'throughput': feasibility['throughput']['meets_clinical_requirement'],
        'size': feasibility['model_size']['convenient_deployment'],
    }
    feasibility_score = sum(scores.values()) / len(scores)
    
    feasibility['overall'] = {
        'feasibility_score': round(feasibility_score, 2),
        'deployment_ready': feasibility_score >= 0.75,
        'recommendations': generate_deployment_recommendations(scores, model_size_mb, latency_ms),
    }
    
    return feasibility


def generate_deployment_recommendations(
    scores: Dict[str, bool],
    model_size_mb: float,
    latency_ms: float,
) -> List[str]:
    """Generate actionable deployment recommendations based on feasibility analysis."""
    recommendations = []
    
    if not scores['gpu_fits']:
        recommendations.append("⚠️ Model exceeds standard GPU VRAM - consider quantization (INT8) or model pruning")
    else:
        recommendations.append("✓ Fits on standard clinical GPU workstations")
    
    if not scores['real_time']:
        if latency_ms > 1000:
            recommendations.append("⚠️ Latency too high for real-time - consider batch processing or GPU optimization")
        else:
            recommendations.append("⚠️ Latency above optimal - consider batch processing to improve throughput")
    else:
        recommendations.append("✓ Real-time inference capable")
    
    if not scores['throughput']:
        recommendations.append("⚠️ Throughput may be limiting for high-volume screening - consider GPU upgrades")
    else:
        recommendations.append("✓ Sufficient throughput for clinical workflows")
    
    if not scores['size']:
        if model_size_mb > 1000:
            recommendations.append("⚠️ Large model size - consider edge deployment or server-based inference")
        else:
            recommendations.append("⚠️ Model size larger than ideal - consider compression techniques")
    else:
        recommendations.append("✓ Model easily deployable to workstations")
    
    return recommendations


def print_efficiency_report(report: Dict) -> None:
    """Pretty print efficiency report to console."""
    print("\n" + "=" * 80)
    print("EFFICIENCY METRICS REPORT".center(80))
    print("=" * 80)
    
    # Parameters
    print("\n[PARAMETERS]")
    print(f"  Total Parameters: {report['parameters']['total_parameters']:,}")
    print(f"  Trainable: {report['parameters']['trainable_parameters']:,}")
    print(f"  Frozen: {report['parameters']['frozen_parameters']:,}")
    print(f"  Formatted: {report['parameters']['formatted']['total']}")
    
    # FLOPs
    print("\n[FLOPS]")
    print(f"  Total FLOPs: {report['flops']['formatted']}")
    
    # Inference Performance
    perf = report['inference_performance']
    print("\n[INFERENCE PERFORMANCE]")
    print(f"  Batch Size: {perf['batch_size']}")
    print(f"  Latency: {perf['latency_ms_mean']:.2f} ± {perf['latency_ms_std']:.2f} ms")
    print(f"  Throughput: {perf['throughput_imgs_per_sec']:.1f} images/sec")
    
    # Memory
    print("\n[MEMORY FOOTPRINT]")
    print(f"  Model Weights: {report['memory']['formatted']['model_weights']}")
    print(f"  Peak Memory: {report['memory']['formatted']['peak_memory']}")
    
    # Deployment Analysis
    depl = report['deployment_analysis']
    print("\n[DEPLOYMENT FEASIBILITY]")
    
    print("\n  GPU Memory:")
    for gpu_name, gpu_info in depl['gpu_memory'].items():
        status = "✓" if gpu_info['fits'] else "✗"
        print(f"    {status} {gpu_name}: {gpu_info['memory_margin_gb']}GB margin available")
    
    print("\n  Latency (Real-time requirement: <500ms):")
    latency = depl['latency']
    status = "✓" if latency['meets_real_time'] else "✗"
    print(f"    {status} {latency['latency_ms']}ms (x{latency['speedup_needed']:.1f} target)")
    
    print("\n  Throughput (Clinical requirement: ≥60 img/sec):")
    throughput = depl['throughput']
    status = "✓" if throughput['meets_clinical_requirement'] else "✗"
    print(f"    {status} {throughput['throughput_imgs_per_sec']} img/sec")
    
    print("\n  Model Size:")
    size = depl['model_size']
    print(f"    {size['model_size_mb']}MB - {size['recommendation']}")
    
    print(f"\n  Overall Feasibility: {depl['overall']['feasibility_score']:.0%}")
    print(f"  Deployment Ready: {'YES' if depl['overall']['deployment_ready'] else 'NO'}")
    
    print("\n  Recommendations:")
    for rec in depl['overall']['recommendations']:
        print(f"    • {rec}")
    
    print("\n" + "=" * 80 + "\n")
