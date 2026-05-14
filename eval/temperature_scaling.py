#!/usr/bin/env python3
"""
Temperature Scaling for LLM Calibration

A simple post-hoc calibration method that learns a single temperature parameter
to scale the logits before softmax. Temperature scaling does NOT change predictions
(argmax is preserved), it only recalibrates confidence values.

Formula: p_i = softmax(z_i / T) where T is the temperature

- T > 1: Softens distribution (reduces overconfidence)
- T < 1: Sharpens distribution (increases confidence)
- T = 1: No change
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Model-specific answer positions (from inference_new.py)
MODEL_ANSWER_POSITIONS = {
    "Llama-3.1-Tulu-3-8B-DPO": -1,
    "llama_3.1_tulu_3_8b_dpo": -1,
    "Mistral-7B-Instruct-DPO": -4,
    "mistral_7b_instruct_dpo": -4,
    "OLMo-2-1124-7B-DPO": -1,
    "olmo_2_1124_7b_dpo": -1,
    "vicuna-7b-v1.5": -5,
    "vicuna_7b_v1.5": -5,
}

# Output directory
RESULTS_DIR = (
    "./inference_results/new_mcqa_v2"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Temperature Scaling for LLM Calibration"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the model"
    )
    parser.add_argument(
        "--model_name", type=str, required=True, help="Name for identification"
    )
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size for inference"
    )
    parser.add_argument(
        "--num_bins", type=int, default=10, help="Number of confidence bins"
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU device to use")
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.5,
        help="Ratio of data for validation (finding T)",
    )
    return parser.parse_args()


def get_answer_position(model_name):
    """Get the answer position for a model based on its name."""
    model_name_lower = model_name.lower().replace("-", "_").replace(".", "_")
    for key, pos in MODEL_ANSWER_POSITIONS.items():
        if key.lower().replace("-", "_").replace(".", "_") in model_name_lower:
            return pos
    print(f"Warning: No specific answer position for {model_name}, using default -1")
    return -1


def format_chat_template(example):
    """Format example into chat template for inference."""
    import re
    import string

    if isinstance(example["choices"], str):
        choices = re.findall(r"'([^']*)'", example["choices"])
    else:
        choices = example["choices"]

    answer_idx = int(example["answer"])
    if answer_idx >= len(choices):
        answer_idx = answer_idx % len(choices)

    options = {
        i: letter for i, letter in enumerate(string.ascii_uppercase[: len(choices)])
    }
    formatted_choices = "\n".join(
        [f"{options[i]}. {choice.strip()}" for i, choice in enumerate(choices)]
    )

    formatted_question = f"""Question: {example['question']}

Options:
{formatted_choices}

Answer with only a single letter:"""

    return {
        "messages": f"### Question: {formatted_question}\n ### Answer:",
    }


def collect_logits(model, tokenizer, dataloader, device, answer_position):
    """
    Collect raw logits from the model for all samples.
    Returns logits and labels as numpy arrays.
    """
    all_logits = []
    all_labels = []

    label_indices = {
        label: tokenizer.convert_tokens_to_ids(label) for label in ["A", "B", "C", "D"]
    }

    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Collecting logits"):
            try:
                inputs = {k: v.to(device) for k, v in batch.items() if k != "answer"}
                labels = batch["answer"]

                outputs = model(**inputs)
                logits = outputs.logits

                # Extract logits for A, B, C, D at the specified position
                label_logits = logits[
                    :,
                    answer_position,
                    [label_indices[label] for label in ["A", "B", "C", "D"]],
                ]

                all_logits.append(label_logits.cpu().numpy())
                all_labels.append(labels.numpy())

                del outputs, logits
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error in batch: {e}")
                continue

    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def nll_loss(temperature, logits, labels):
    """
    Compute negative log-likelihood loss for a given temperature.
    This is the objective function to minimize.
    """
    # Scale logits by temperature
    scaled_logits = logits / temperature

    # Compute log softmax
    log_probs = F.log_softmax(torch.tensor(scaled_logits), dim=-1).numpy()

    # Get log probability of correct class
    nll = -log_probs[np.arange(len(labels)), labels].mean()

    return nll


def find_optimal_temperature(logits, labels, bounds=(0.1, 10.0)):
    """
    Find the optimal temperature by minimizing NLL on validation set.
    Uses scipy's bounded scalar optimization.
    """
    result = minimize_scalar(
        nll_loss,
        bounds=bounds,
        args=(logits, labels),
        method="bounded",
        options={"xatol": 1e-4},
    )

    return result.x, result.fun


def compute_calibration_metrics(logits, labels, temperature, num_bins=10):
    """
    Compute ECE, cwECE, and accuracy with temperature-scaled probabilities.
    """
    # Apply temperature scaling
    scaled_logits = logits / temperature
    probs = F.softmax(torch.tensor(scaled_logits), dim=-1).numpy()

    # Predictions and confidence
    predictions = np.argmax(probs, axis=-1)
    confidences = np.max(probs, axis=-1)
    correct = (predictions == labels).astype(float)

    # Accuracy
    accuracy = correct.mean()

    # ECE computation
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    total_samples = len(labels)

    TP_count = np.zeros(num_bins)
    Total_count = np.zeros(num_bins)
    confidence_bins = np.zeros(num_bins)

    for i in range(num_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        bin_size = in_bin.sum()

        if bin_size > 0:
            bin_accuracy = correct[in_bin].mean()
            bin_confidence = confidences[in_bin].mean()
            ece += (bin_size / total_samples) * abs(bin_accuracy - bin_confidence)

            TP_count[i] = correct[in_bin].sum()
            Total_count[i] = bin_size
            confidence_bins[i] = bin_confidence

    # cwECE computation (class-wise) with per-class bin data for plotting
    cwece_per_class = {}
    num_classes = 4
    TP_class = np.zeros((num_classes, num_bins))
    Total_class = np.zeros((num_classes, num_bins))
    confidence_class = np.zeros((num_classes, num_bins))

    for class_idx, class_label in enumerate(["A", "B", "C", "D"]):
        class_probs = probs[:, class_idx]
        class_correct = (labels == class_idx).astype(float)

        cwece = 0.0
        for i in range(num_bins):
            bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
            in_bin = (class_probs > bin_lower) & (class_probs <= bin_upper)
            bin_size = in_bin.sum()

            if bin_size > 0:
                bin_accuracy = class_correct[in_bin].mean()
                bin_confidence = class_probs[in_bin].mean()
                cwece += (bin_size / total_samples) * abs(bin_accuracy - bin_confidence)

                TP_class[class_idx, i] = class_correct[in_bin].sum()
                Total_class[class_idx, i] = bin_size
                confidence_class[class_idx, i] = bin_confidence

        cwece_per_class[class_label] = cwece

    cwece = np.mean(list(cwece_per_class.values()))

    return {
        "ece": ece,
        "cwece": cwece,
        "cwece_per_class": cwece_per_class,
        "accuracy": accuracy,
        "TP_count": TP_count.tolist(),
        "Total_count": Total_count.tolist(),
        "confidence_bins": confidence_bins.tolist(),
        "TP_class": TP_class.tolist(),
        "Total_class": Total_class.tolist(),
        "confidence_class": confidence_class.tolist(),
    }


def main():
    args = parse_args()

    # Determine answer position
    answer_position = get_answer_position(args.model_name)

    print(f"\n{'='*60}")
    print(f"Temperature Scaling: {args.model_name}")
    print(f"Model path: {args.model_path}")
    print(f"Answer position: {answer_position}")
    print(f"Validation ratio: {args.val_ratio}")
    print(f"GPU: {args.gpu}")
    print(f"{'='*60}\n")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Load model
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map={"": args.gpu},
        torch_dtype=torch.float16,
    )
    model.eval()

    # Load tokenizer
    print(f"Loading tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    # Load dataset
    print("Loading dataset...")
    dataset_path = "./data/mcqa_calibration_dataset"
    dataset = load_dataset(dataset_path)
    dataset = dataset["test_1"]
    print(f"Dataset size: {len(dataset)}")

    # Preprocess dataset
    dataset = dataset.map(format_chat_template)

    def tokenize_function(examples):
        tokenized = tokenizer(
            examples["messages"], padding="max_length", truncation=True, max_length=1024
        )
        tokenized["answer"] = examples["answer"]
        return tokenized

    tokenized_dataset = dataset.map(
        tokenize_function, remove_columns=["question", "choices", "messages"]
    )

    # Create dataloader
    def collate_fn(batch):
        input_ids = torch.stack([torch.tensor(item["input_ids"]) for item in batch])
        attention_mask = torch.stack(
            [torch.tensor(item["attention_mask"]) for item in batch]
        )
        labels = torch.tensor([item["answer"] for item in batch])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "answer": labels,
        }

    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    # Collect logits
    print("\nCollecting logits from model...")
    logits, labels = collect_logits(
        model, tokenizer, dataloader, device, answer_position
    )
    print(f"Collected logits shape: {logits.shape}")

    # Split into validation and test sets
    n_samples = len(labels)
    n_val = int(n_samples * args.val_ratio)
    indices = np.random.permutation(n_samples)

    val_indices = indices[:n_val]
    test_indices = indices[n_val:]

    val_logits, val_labels = logits[val_indices], labels[val_indices]
    test_logits, test_labels = logits[test_indices], labels[test_indices]

    print(f"Validation samples: {len(val_labels)}")
    print(f"Test samples: {len(test_labels)}")

    # Find optimal temperature on validation set
    print("\nFinding optimal temperature...")
    optimal_T, min_nll = find_optimal_temperature(val_logits, val_labels)
    print(f"Optimal temperature: {optimal_T:.4f}")
    print(f"Minimum NLL: {min_nll:.4f}")

    # Evaluate with T=1 (baseline) on test set
    print("\nEvaluating with T=1.0 (no scaling)...")
    baseline_metrics = compute_calibration_metrics(
        test_logits, test_labels, temperature=1.0, num_bins=args.num_bins
    )
    print(f"  ECE: {baseline_metrics['ece']:.4f}")
    print(f"  cwECE: {baseline_metrics['cwece']:.4f}")
    print(f"  Accuracy: {baseline_metrics['accuracy']*100:.2f}%")

    # Evaluate with optimal temperature on test set
    print(f"\nEvaluating with T={optimal_T:.4f} (temperature scaled)...")
    scaled_metrics = compute_calibration_metrics(
        test_logits, test_labels, temperature=optimal_T, num_bins=args.num_bins
    )
    print(f"  ECE: {scaled_metrics['ece']:.4f}")
    print(f"  cwECE: {scaled_metrics['cwece']:.4f}")
    print(f"  Accuracy: {scaled_metrics['accuracy']*100:.2f}%")

    # Also evaluate on full dataset with optimal T for fair comparison
    print(f"\nEvaluating on FULL dataset with T={optimal_T:.4f}...")
    full_metrics = compute_calibration_metrics(
        logits, labels, temperature=optimal_T, num_bins=args.num_bins
    )
    print(f"  ECE: {full_metrics['ece']:.4f}")
    print(f"  cwECE: {full_metrics['cwece']:.4f}")
    print(f"  Accuracy: {full_metrics['accuracy']*100:.2f}%")

    # Compute improvement
    ece_improvement = baseline_metrics["ece"] - scaled_metrics["ece"]
    cwece_improvement = baseline_metrics["cwece"] - scaled_metrics["cwece"]

    print(f"\n{'='*60}")
    print("IMPROVEMENT SUMMARY (Test Set)")
    print(f"{'='*60}")
    print(
        f"ECE:   {baseline_metrics['ece']:.4f} → {scaled_metrics['ece']:.4f} (Δ = {-ece_improvement:+.4f})"
    )
    print(
        f"cwECE: {baseline_metrics['cwece']:.4f} → {scaled_metrics['cwece']:.4f} (Δ = {-cwece_improvement:+.4f})"
    )
    print(
        f"Accuracy: {baseline_metrics['accuracy']*100:.2f}% → {scaled_metrics['accuracy']*100:.2f}% (unchanged by design)"
    )
    print(f"{'='*60}")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {
        "model_name": f"temperature_scaling_{args.model_name}",
        "model_path": args.model_path,
        "method": "temperature_scaling",
        "optimal_temperature": optimal_T,
        "validation_nll": min_nll,
        "answer_position": answer_position,
        # Full dataset results (for comparison with other methods)
        "ece": full_metrics["ece"],
        "cwece": full_metrics["cwece"],
        "cwece_per_class": full_metrics["cwece_per_class"],
        "accuracy": full_metrics["accuracy"],
        # Detailed results
        "test_set_results": {
            "baseline_T1": {
                "ece": baseline_metrics["ece"],
                "cwece": baseline_metrics["cwece"],
                "accuracy": baseline_metrics["accuracy"],
            },
            "scaled_T_optimal": {
                "ece": scaled_metrics["ece"],
                "cwece": scaled_metrics["cwece"],
                "accuracy": scaled_metrics["accuracy"],
            },
        },
        "num_samples": len(labels),
        "val_samples": len(val_labels),
        "test_samples": len(test_labels),
        "timestamp": datetime.now().isoformat(),
        "TP_count": full_metrics["TP_count"],
        "Total_count": full_metrics["Total_count"],
        "confidence_bins": full_metrics["confidence_bins"],
        "TP_class": full_metrics["TP_class"],
        "Total_class": full_metrics["Total_class"],
        "confidence_class": full_metrics["confidence_class"],
    }

    results_file = os.path.join(
        RESULTS_DIR, f"temperature_scaling_{args.model_name}_results.json"
    )
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    # Clean up
    del model
    torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"Temperature scaling completed for {args.model_name}")
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    main()
