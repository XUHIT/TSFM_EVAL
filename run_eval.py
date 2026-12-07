"""Entry point for zero-shot Time Series Foundation Model evaluation.

Environment notes:
    - tsfm_thuml: Timer / Sundial / Time-MoE (transformers==4.40.1)
    - tsfm_other: Chronos-2 / TimesFM-2.0    (transformers>=4.41)

Examples:
    python run_eval.py --model timer --dataset GEFC12_station_1_1h.csv
    python run_eval.py --model chronos2 --dataset all --seq_len 480 --pred_len 16
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.benchmark_dataset import PowerBenchmarkDataset
from metrics.point_metrics import compute_metrics
from models import get_model_wrapper
from utils.common import load_config, set_seed


def evaluate_model(
    model_name: str,
    model_path: str,
    dataset_path: str,
    root_path: str,
    seq_len: int = 480,
    pred_len: int = 16,
    batch_size: int = 32,
    device: str = "cuda",
    num_samples: int = 20,
    clip_predictions: bool = True,
    verbose: bool = True,
) -> dict:
    """Evaluate a single foundation model on a single univariate benchmark dataset.

    Args:
        model_name: Registered model key (e.g., ``'timer'``, ``'sundial'``).
        model_path: Local checkpoint path or Hugging Face repository ID.
        dataset_path: Dataset filename inside ``root_path``.
        root_path: Directory containing dataset files.
        seq_len: Input lookback window length.
        pred_len: Forecast horizon length.
        batch_size: Inference batch size.
        device: Inference device (``'cuda'`` or ``'cpu'``).
        num_samples: Monte Carlo sample count for probabilistic models.
        clip_predictions: Whether to clip predictions to ``[0, 1]`` before scoring.
        verbose: Whether to print dataset and progress summaries.

    Returns:
        Dictionary with ``rmse`` and ``mae`` scores.
    """
    dataset = PowerBenchmarkDataset(
        root_path=root_path,
        data_path=dataset_path,
        flag="test",
        seq_len=seq_len,
        pred_len=pred_len,
    )

    if verbose:
        total_len = len(dataset.data)
        print("    Dataset summary:")
        print(f"      - Total length : {total_len}")
        print(
            f"      - Split (7/1/2): train={dataset.num_train}, "
            f"val={dataset.num_val}, test={dataset.num_test}"
        )
        print(f"      - Test windows : {len(dataset)}")
        print(f"      - Window config: seq_len={seq_len}, pred_len={pred_len}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    wrapper_class = get_model_wrapper(model_name)
    if model_name == "sundial":
        wrapper = wrapper_class(model_path, device, num_samples=num_samples)
    elif model_name == "timesfm20":
        wrapper = wrapper_class(model_path, device, pred_len=pred_len)
    else:
        wrapper = wrapper_class(model_path, device)

    wrapper.load_model()

    all_predictions = []
    all_targets = []

    if verbose:
        print(f"    Evaluating... ({len(dataset)} windows, {len(dataloader)} batches)")

    for batch_x, batch_y in tqdm(dataloader, desc=f"  {model_name}", leave=False):
        input_seq = batch_x.numpy()
        target = batch_y.numpy().squeeze(-1)

        predictions = wrapper.predict(input_seq, pred_len)
        if clip_predictions:
            predictions = np.clip(predictions, 0.0, 1.0)

        all_predictions.append(predictions)
        all_targets.append(target)

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    return compute_metrics(all_predictions, all_targets)


def save_results_to_txt(
    results: dict,
    seq_len: int,
    pred_len: int,
    output_path: str,
) -> None:
    """Append evaluation metrics to a plain-text log file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 60}\n")
        f.write(f"Evaluation Time: {timestamp}\n")
        f.write(f"{'=' * 60}\n")

        for model_name, model_results in results.items():
            for dataset_name, metrics in model_results.items():
                if "error" in metrics:
                    f.write(
                        f"Model: {model_name:<12} | Dataset: {dataset_name:<30} | "
                        f"seq_len: {seq_len} | pred_len: {pred_len} | ERROR: {metrics['error']}\n"
                    )
                else:
                    f.write(
                        f"Model: {model_name:<12} | Dataset: {dataset_name:<30} | "
                        f"seq_len: {seq_len} | pred_len: {pred_len} | "
                        f"RMSE: {metrics['rmse']:.6f} | MAE: {metrics['mae']:.6f}\n"
                    )

    print(f"\nResults appended to: {output_path}")


def main() -> dict:
    parser = argparse.ArgumentParser(
        description="Zero-shot evaluation runner for Time Series Foundation Models"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="timer",
        help="Model key (timer, sundial, timemoe, chronos2, timesfm20) or 'all'",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="GEFC12_station_1_1h.csv",
        help="Dataset filename inside data root or 'all'",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval_config.yaml",
        help="Path to YAML evaluation config",
    )
    parser.add_argument(
        "--model_base_path",
        type=str,
        default=None,
        help="Override base directory for model checkpoints (or set TSFM_MODEL_DIR)",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Override root directory containing dataset files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_results.txt",
        help="Output log file path",
    )
    parser.add_argument("--seq_len", type=int, default=480, help="Input context length")
    parser.add_argument("--pred_len", type=int, default=16, help="Forecast horizon length")
    parser.add_argument("--batch_size", type=int, default=32, help="Inference batch size")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no_clip",
        action="store_true",
        help="Disable clipping predictions to [0, 1] before metric computation",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    config_path = (
        args.config
        if os.path.isabs(args.config)
        else os.path.join(PROJECT_ROOT, args.config)
    )
    config = load_config(config_path)

    models_to_eval = (
        list(config["models"]["available"].keys())
        if args.model == "all"
        else [args.model]
    )
    datasets_to_eval = (
        config["data"]["datasets"] if args.dataset == "all" else [args.dataset]
    )

    model_base_path = (
        args.model_base_path
        or os.environ.get("TSFM_MODEL_DIR")
        or config["models"]["base_path"]
    )
    data_root_path = (
        args.data_root
        if args.data_root
        else os.path.join(PROJECT_ROOT, config["data"]["root_path"])
    )
    output_path = (
        args.output
        if os.path.isabs(args.output)
        else os.path.join(PROJECT_ROOT, args.output)
    )

    results = {}

    print("=" * 60)
    print("TSFM Zero-Shot Evaluation")
    print(f"Config: seq_len={args.seq_len}, pred_len={args.pred_len}, device={args.device}")
    print("=" * 60)

    for model_name in models_to_eval:
        if model_name not in config["models"]["available"]:
            print(f"Skipping unconfigured model: {model_name}")
            continue

        model_subpath = config["models"]["available"][model_name]
        model_path = os.path.join(model_base_path, model_subpath)

        print(f"\nModel: {model_name}")
        print("-" * 40)
        results[model_name] = {}

        for dataset_name in datasets_to_eval:
            print(f"  Dataset: {dataset_name}")
            try:
                metrics = evaluate_model(
                    model_name=model_name,
                    model_path=model_path,
                    dataset_path=dataset_name,
                    root_path=data_root_path,
                    seq_len=args.seq_len,
                    pred_len=args.pred_len,
                    batch_size=args.batch_size,
                    device=args.device,
                    num_samples=config["sampling"]["num_samples"],
                    clip_predictions=not args.no_clip,
                )
                results[model_name][dataset_name] = metrics
                print(f"    RMSE: {metrics['rmse']:.6f} | MAE: {metrics['mae']:.6f}")
            except Exception as exc:
                print(f"    ERROR: {exc}")
                results[model_name][dataset_name] = {"error": str(exc)}

    print("\n" + "=" * 60)
    print("Summary (RMSE / MAE)")
    print("=" * 60)

    header = f"{'Model':<12}"
    for dataset in datasets_to_eval:
        short_name = dataset.split(".")[0][:15]
        header += f" | {short_name:<15}"
    print(header)
    print("-" * len(header))

    for model_name in models_to_eval:
        if model_name not in results:
            continue
        row = f"{model_name:<12}"
        for dataset in datasets_to_eval:
            if dataset in results[model_name]:
                m = results[model_name][dataset]
                if "error" in m:
                    row += f" | {'ERROR':<15}"
                else:
                    row += f" | {m['rmse']:.4f}/{m['mae']:.4f}"
            else:
                row += f" | {'N/A':<15}"
        print(row)

    save_results_to_txt(results, args.seq_len, args.pred_len, output_path)
    return results


if __name__ == "__main__":
    main()
