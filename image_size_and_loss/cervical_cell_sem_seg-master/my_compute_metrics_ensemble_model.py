import argparse
import re
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(
    description='Evaluate four trained U-Net models and their probability-averaged ensemble.'
)
parser.add_argument('--gpu_devices', '--CUDA_VISIBLE_DEVICES', dest='gpu_devices', default='0')
parser.add_argument('--task_type', choices=('cyto_ins', 'nuc_ins'), default='nuc_ins')
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--image_shape', nargs=2, type=int, default=(256, 256))
parser.add_argument('--model_type', choices=('Unet', 'UnetPlusPlus'), default=None)
parser.add_argument('--encoder_name', choices=('resnet34', 'densenet121'), default=None)
parser.add_argument('--model_root', type=Path, default=ROOT / 'trained_models' / 'imagenet_encoder')
parser.add_argument('--run_id', default='')
parser.add_argument('--output_file', type=Path, default=None)
args = parser.parse_args()
if (args.model_type is None) != (args.encoder_name is None):
    parser.error('--model_type and --encoder_name must be supplied together.')

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_devices

import numpy as np
import torch
from torch.cuda.amp import autocast

from libs.neuralNetworks.semanticSegmentation.dataset.my_dataset import Dataset_SEM_SEG, get_dataset
from libs.neuralNetworks.semanticSegmentation.metrics.metrics_numpy import get_confusion_matrix
from libs.neuralNetworks.semanticSegmentation.models.my_get_model_helper import get_model_smp


IMAGE_SHAPE = tuple(args.image_shape)
THRESHOLD = 0.5
MODEL_CONFIGS = (
    ('Unet', 'resnet34'),
    ('Unet', 'densenet121'),
    ('UnetPlusPlus', 'resnet34'),
    ('UnetPlusPlus', 'densenet121'),
)
CHECKPOINT_PATTERN = re.compile(r'^valid_loss_([0-9]+(?:\.[0-9]+)?)_epoch(\d+)\.pth$')


def select_best_checkpoint(model_dir):
    candidates = []
    for checkpoint in model_dir.glob('valid_loss_*_epoch*.pth'):
        match = CHECKPOINT_PATTERN.match(checkpoint.name)
        if match:
            validation_loss = float(match.group(1))
            epoch = int(match.group(2))
            candidates.append((validation_loss, -epoch, checkpoint))
    if not candidates:
        raise FileNotFoundError(f'No validation-loss checkpoints found in {model_dir}')
    return min(candidates)[2]


def calculate_metrics(predictions, labels):
    tp, tn, fp, fn = get_confusion_matrix(predictions, labels, threshold=THRESHOLD)
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity
        else 0.0
    )
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'f1': float(f1),
        'dice': float(dice),
        'iou': float(iou),
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
    }


def predict(model, images, device):
    model.to(device)
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(images), args.batch_size):
            batch = torch.from_numpy(images[start:start + args.batch_size]).to(
                device=device,
                dtype=torch.float32,
            )
            with autocast(enabled=device.type == 'cuda'):
                probabilities = torch.sigmoid(model(batch))
            predictions.append(probabilities.float().cpu().numpy().astype(np.float16))
    return np.concatenate(predictions, axis=0)


def image_bootstrap_intervals(predictions, labels, sampling_times=500):
    tp, tn, fp, fn = get_confusion_matrix(predictions, labels, threshold=THRESHOLD)
    counts_by_image = []
    for image_index in range(len(labels)):
        image_counts = get_confusion_matrix(
            predictions[image_index],
            labels[image_index],
            threshold=THRESHOLD,
        )
        counts_by_image.append(image_counts)
    counts_by_image = np.asarray(counts_by_image, dtype=np.int64)
    rng = np.random.default_rng(0)
    sampled_indices = rng.integers(
        0,
        len(counts_by_image),
        size=(sampling_times, len(counts_by_image)),
    )
    sampled_counts = counts_by_image[sampled_indices].sum(axis=1)
    tp_samples, tn_samples, fp_samples, fn_samples = sampled_counts.T

    def divide_or_one(numerator, denominator):
        return np.divide(
            numerator,
            denominator,
            out=np.ones(sampling_times, dtype=np.float64),
            where=denominator > 0,
        )

    dice_values = divide_or_one(
        2 * tp_samples,
        2 * tp_samples + fp_samples + fn_samples,
    )
    sensitivity_values = divide_or_one(tp_samples, tp_samples + fn_samples)
    specificity_values = divide_or_one(tn_samples, tn_samples + fp_samples)
    return {
        name: tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))
        for name, values in (
            ('dice', dice_values),
            ('sensitivity', sensitivity_values),
            ('specificity', specificity_values),
        )
    }


def main():
    if args.batch_size < 1:
        raise ValueError('--batch_size must be at least 1.')
    if any(dimension < 1 for dimension in IMAGE_SHAPE):
        raise ValueError('--image_shape dimensions must be at least 1.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check the selected environment and GPU driver.')

    device = torch.device('cuda:0')
    print(f'Using GPU: {torch.cuda.get_device_name(device)}')

    test_csv = ROOT / 'datafiles' / args.task_type / 'test.csv'
    dataset = Dataset_SEM_SEG(
        csv_file=test_csv,
        image_shape=IMAGE_SHAPE,
        mask_thresholds=((100, 255),),
    )
    if len(dataset) == 0:
        raise ValueError(f'Test dataset is empty: {test_csv}')
    images, labels = get_dataset(
        dataset,
        batch_size=1,
        num_workers=0,
        pin_memory=True,
    )
    print(f'Test images: {len(images)}; input size: {IMAGE_SHAPE[0]}x{IMAGE_SHAPE[1]}')

    model_root = args.model_root
    if not model_root.is_absolute():
        model_root = ROOT / model_root
    model_root = model_root / args.task_type
    model_configs = MODEL_CONFIGS
    run_ensemble = args.model_type is None
    if not run_ensemble:
        model_configs = ((args.model_type, args.encoder_name),)

    member_predictions = []
    model_results = []

    for model_type, encoder_name in model_configs:
        model_name = f'{model_type}_{encoder_name}'
        model_dir = model_root / model_name
        if args.run_id:
            model_dir = model_dir / args.run_id
        checkpoint = select_best_checkpoint(model_dir)
        print(f'Loading {model_name}: {checkpoint.name}')
        model = get_model_smp(
            model_type=model_type,
            encoder_name=encoder_name,
            encoder_weights=None,
            model_file=checkpoint,
        )
        predictions = predict(model, images, device)
        metrics = calculate_metrics(predictions, labels)
        model_results.append((model_name, checkpoint, metrics))
        member_predictions.append(predictions)
        print(
            f'{model_name}: Dice={metrics["dice"]:.4f}, '
            f'Sensitivity={metrics["sensitivity"]:.4f}, '
            f'Specificity={metrics["specificity"]:.4f}'
        )
        del model
        torch.cuda.empty_cache()

    ensemble_metrics = None
    intervals = None
    if run_ensemble:
        ensemble_predictions = np.mean(
            np.stack(member_predictions, axis=0),
            axis=0,
            dtype=np.float32,
        )
        ensemble_metrics = calculate_metrics(ensemble_predictions, labels)
        intervals = image_bootstrap_intervals(
            ensemble_predictions,
            labels,
            sampling_times=500,
        )
        print(
            f'Four-model ensemble: Dice={ensemble_metrics["dice"]:.4f}, '
            f'Sensitivity={ensemble_metrics["sensitivity"]:.4f}, '
            f'Specificity={ensemble_metrics["specificity"]:.4f}'
        )

    output_file = args.output_file
    if output_file is None:
        if run_ensemble:
            output_name = f'{args.task_type}_four_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
        else:
            output_name = (
                f'{args.task_type}_{args.model_type}_{args.encoder_name}_'
                f'{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
            )
        output_file = ROOT / 'ensemble_results' / output_name
    elif not output_file.is_absolute():
        output_file = ROOT / output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)

    report_title = (
        f'Cx22 {args.task_type.upper()} FOUR-MODEL EVALUATION'
        if run_ensemble
        else f'Cx22 {args.task_type.upper()} {args.model_type} {args.encoder_name} TEST EVALUATION'
    )
    lines = [
        report_title,
        '=' * 72,
        f'Completed: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'Test CSV: {test_csv}',
        f'Test samples: {len(images)}',
        f'Image size: {IMAGE_SHAPE[0]} x {IMAGE_SHAPE[1]}',
        f'Prediction threshold: {THRESHOLD:.2f}',
        f'GPU: {torch.cuda.get_device_name(device)}',
        f'Inference batch size: {args.batch_size}',
        '',
        'INDIVIDUAL MODELS',
        '-' * 72,
    ]
    for model_name, checkpoint, metrics in model_results:
        lines.extend([
            f'{model_name}',
            f'  Checkpoint: {checkpoint}',
            f'  Accuracy: {metrics["accuracy"]:.6f}',
            f'  Precision: {metrics["precision"]:.6f}',
            f'  Sensitivity: {metrics["sensitivity"]:.6f}',
            f'  Specificity: {metrics["specificity"]:.6f}',
            f'  F1: {metrics["f1"]:.6f}',
            f'  Dice: {metrics["dice"]:.6f}',
            f'  IoU: {metrics["iou"]:.6f}',
        ])
    if run_ensemble:
        lines.extend([
            '',
            'FOUR-MODEL ENSEMBLE',
            '-' * 72,
            f'Accuracy: {ensemble_metrics["accuracy"]:.6f}',
            f'Precision: {ensemble_metrics["precision"]:.6f}',
            f'Sensitivity: {ensemble_metrics["sensitivity"]:.6f}',
            f'Specificity: {ensemble_metrics["specificity"]:.6f}',
            f'F1: {ensemble_metrics["f1"]:.6f}',
            f'Dice: {ensemble_metrics["dice"]:.6f}',
            f'IoU: {ensemble_metrics["iou"]:.6f}',
            f'TP: {ensemble_metrics["tp"]}',
            f'TN: {ensemble_metrics["tn"]}',
            f'FP: {ensemble_metrics["fp"]}',
            f'FN: {ensemble_metrics["fn"]}',
            '',
            'ENSEMBLE 95% IMAGE-LEVEL BOOTSTRAP CONFIDENCE INTERVALS (500 resamples)',
            '-' * 72,
            f'Dice: [{intervals["dice"][0]:.6f}, {intervals["dice"][1]:.6f}]',
            f'Sensitivity: [{intervals["sensitivity"][0]:.6f}, {intervals["sensitivity"][1]:.6f}]',
            f'Specificity: [{intervals["specificity"][0]:.6f}, {intervals["specificity"][1]:.6f}]',
        ])
    output_file.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Results saved to: {output_file}')


if __name__ == '__main__':
    main()
