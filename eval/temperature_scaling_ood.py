#!/usr/bin/env python3
"""
Out-of-Domain Temperature Scaling for LLM Calibration

This script optimizes temperature on Alpaca dataset and evaluates on MCQA dataset.
This provides a fair comparison with other methods that train on Alpaca and test on MCQA.

Key difference from in-domain temperature_scaling.py:
- Optimizes T on Alpaca validation data (out-of-domain)
- Evaluates on MCQA test data
- Saves both Alpaca validation and MCQA test metrics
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

# Model-specific answer positions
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
        description="Out-of-Domain Temperature Scaling: Optimize on Alpaca, Test on MCQA"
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
        "--alpaca_val_size",
        type=int,
        default=1000,
        help="Number of Alpaca samples for validation (finding T)",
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


def format_alpaca_as_mcqa(example):
    """
    Format Alpaca instruction-response pairs as MCQA.
    We create synthetic choices where the correct answer is the first word of the response.
    """
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")
    output = example.get("output", "")

    # Create a simple question from instruction
    if input_text:
        question = f"{instruction}\n{input_text}"
    else:
        question = instruction

    # For Alpaca, we'll create synthetic MCQA by using first words/phrases
    # We'll use 4 random wrong answers and the correct one
    # The "correct answer" is always option A for simplicity in this synthetic setup
    correct_answer = (
        output[:50] if len(output) > 50 else output
    )  # Truncate long outputs

    # Create distractors (just placeholders - the key is to learn temperature from logits)
    distractors = [
        "This is incorrect option B.",
        "This is incorrect option C.",
        "This is incorrect option D.",
    ]

    choices = [correct_answer] + distractors

    formatted_question = f"""Question: {question}

Options:
A. {choices[0]}
B. {choices[1]}
C. {choices[2]}
D. {choices[3]}

Answer with only a single letter:"""

    return {
        "messages": f"### Question: {formatted_question}\n ### Answer:",
        "answer": 0,  # Correct answer is always A
    }


def format_mcqa_template(example):
    """Format MCQA example into chat template for inference."""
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
    """Compute negative log-likelihood loss for a given temperature."""
    scaled_logits = logits / temperature
    log_probs = F.log_softmax(torch.tensor(scaled_logits), dim=-1).numpy()
    nll = -log_probs[np.arange(len(labels)), labels].mean()
    return nll


def find_optimal_temperature(logits, labels, bounds=(0.1, 10.0)):
    """Find the optimal temperature by minimizing NLL on validation set."""
    result = minimize_scalar(
        nll_loss,
        bounds=bounds,
        args=(logits, labels),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return result.x, result.fun


def compute_metrics(logits, labels, temperature, num_bins=10):
    """Compute calibration metrics with temperature scaling applied."""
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
    confidence_class_arr = np.zeros((num_classes, num_bins))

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
                confidence_class_arr[class_idx, i] = bin_confidence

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
        "confidence_class": confidence_class_arr.tolist(),
    }


def main():
    args = parse_args()

    # Determine answer position
    answer_position = get_answer_position(args.model_name)

    print(f"\n{'='*60}")
    print(f"Out-of-Domain Temperature Scaling: {args.model_name}")
    print(f"Model path: {args.model_path}")
    print(f"Answer position: {answer_position}")
    print(f"Alpaca validation size: {args.alpaca_val_size}")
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

    # =========================================================================
    # STEP 1: Load Alpaca data and collect logits for temperature optimization
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 1: Collecting logits from Alpaca validation data...")
    print("=" * 60)

    alpaca_path = "./data/alpaca_data_cleaned.json"
    with open(alpaca_path, "r") as f:
        alpaca_data = json.load(f)

    # Use a subset for validation
    alpaca_val = alpaca_data[-args.alpaca_val_size :]
    print(f"Alpaca validation size: {len(alpaca_val)}")

    # Format as MCQA
    alpaca_formatted = [format_alpaca_as_mcqa(ex) for ex in alpaca_val]

    def tokenize_alpaca(examples):
        tokenized = tokenizer(
            [ex["messages"] for ex in examples],
            padding="max_length",
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        tokenized["answer"] = torch.tensor([ex["answer"] for ex in examples])
        return tokenized

    # Create simple dataloader for Alpaca
    alpaca_tokenized = tokenize_alpaca(alpaca_formatted)

    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, tokenized_data):
            self.input_ids = tokenized_data["input_ids"]
            self.attention_mask = tokenized_data["attention_mask"]
            self.answers = tokenized_data["answer"]

        def __len__(self):
            return len(self.answers)

        def __getitem__(self, idx):
            return {
                "input_ids": self.input_ids[idx],
                "attention_mask": self.attention_mask[idx],
                "answer": self.answers[idx],
            }

    alpaca_dataset = SimpleDataset(alpaca_tokenized)
    alpaca_dataloader = DataLoader(
        alpaca_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Collect Alpaca logits
    alpaca_logits, alpaca_labels = collect_logits(
        model, tokenizer, alpaca_dataloader, device, answer_position
    )
    print(f"Collected {len(alpaca_logits)} Alpaca logits")

    # =========================================================================
    # STEP 2: Find optimal temperature on Alpaca data
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 2: Finding optimal temperature on Alpaca validation data...")
    print("=" * 60)

    optimal_temp, val_nll = find_optimal_temperature(alpaca_logits, alpaca_labels)
    print(f"Optimal Temperature (from Alpaca): {optimal_temp:.4f}")
    print(f"Validation NLL: {val_nll:.4f}")

    # Compute Alpaca validation metrics
    alpaca_metrics = compute_metrics(
        alpaca_logits, alpaca_labels, optimal_temp, args.num_bins
    )
    print(f"\nAlpaca Validation Metrics (with T={optimal_temp:.4f}):")
    print(f"  ECE: {alpaca_metrics['ece']:.4f}")
    print(f"  cwECE: {alpaca_metrics['cwece']:.4f}")
    print(f"  Accuracy: {alpaca_metrics['accuracy']*100:.2f}%")

    # =========================================================================
    # STEP 3: Load MCQA test data and collect logits
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: Collecting logits from MCQA test data...")
    print("=" * 60)

    mcqa_path = "./data/mcqa_calibration_dataset"
    mcqa_dataset = load_dataset(mcqa_path)
    mcqa_test = mcqa_dataset["test_1"]
    print(f"MCQA test size: {len(mcqa_test)}")

    # Preprocess MCQA dataset
    mcqa_test = mcqa_test.map(format_mcqa_template)

    def tokenize_mcqa(examples):
        tokenized = tokenizer(
            examples["messages"], padding="max_length", truncation=True, max_length=1024
        )
        tokenized["answer"] = examples["answer"]
        return tokenized

    mcqa_tokenized = mcqa_test.map(
        tokenize_mcqa, remove_columns=["question", "choices", "messages"]
    )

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

    mcqa_dataloader = DataLoader(
        mcqa_tokenized,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Collect MCQA logits
    mcqa_logits, mcqa_labels = collect_logits(
        model, tokenizer, mcqa_dataloader, device, answer_position
    )
    print(f"Collected {len(mcqa_logits)} MCQA logits")

    # =========================================================================
    # STEP 4: Apply temperature and compute MCQA test metrics
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 4: Applying temperature scaling to MCQA test data...")
    print("=" * 60)

    # Apply temperature optimized on Alpaca to MCQA test data
    mcqa_metrics = compute_metrics(
        mcqa_logits, mcqa_labels, optimal_temp, args.num_bins
    )

    # Also compute metrics without temperature scaling (T=1) for comparison
    mcqa_metrics_no_temp = compute_metrics(mcqa_logits, mcqa_labels, 1.0, args.num_bins)

    print(f"\nMCQA Test Metrics (without Temperature Scaling, T=1.0):")
    print(f"  ECE: {mcqa_metrics_no_temp['ece']:.4f}")
    print(f"  cwECE: {mcqa_metrics_no_temp['cwece']:.4f}")
    print(f"  Accuracy: {mcqa_metrics_no_temp['accuracy']*100:.2f}%")

    print(f"\nMCQA Test Metrics (with Out-of-Domain T={optimal_temp:.4f}):")
    print(f"  ECE: {mcqa_metrics['ece']:.4f}")
    print(f"  cwECE: {mcqa_metrics['cwece']:.4f}")
    print(f"  Accuracy: {mcqa_metrics['accuracy']*100:.2f}%")

    ece_improvement = (
        (mcqa_metrics_no_temp["ece"] - mcqa_metrics["ece"])
        / mcqa_metrics_no_temp["ece"]
        * 100
    )
    print(f"\n  ECE Improvement: {ece_improvement:.1f}%")

    # =========================================================================
    # STEP 5: Save results
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 5: Saving results...")
    print("=" * 60)

    results = {
        "model_name": f"temperature_scaling_ood_{args.model_name}",
        "model_path": args.model_path,
        "method": "temperature_scaling_out_of_domain",
        "optimization_dataset": "alpaca",
        "test_dataset": "mcqa",
        "optimal_temperature": float(optimal_temp),
        "alpaca_val_nll": float(val_nll),
        "alpaca_val_size": args.alpaca_val_size,
        # Alpaca validation metrics
        "alpaca_val_ece": float(alpaca_metrics["ece"]),
        "alpaca_val_cwece": float(alpaca_metrics["cwece"]),
        "alpaca_val_accuracy": float(alpaca_metrics["accuracy"]),
        # MCQA test metrics (main results)
        "ece": float(mcqa_metrics["ece"]),
        "cwece": float(mcqa_metrics["cwece"]),
        "accuracy": float(mcqa_metrics["accuracy"]),
        "ece_no_temp": float(mcqa_metrics_no_temp["ece"]),
        "cwece_no_temp": float(mcqa_metrics_no_temp["cwece"]),
        "ece_improvement_percent": float(ece_improvement),
        # Detailed metrics
        "TP_count": mcqa_metrics["TP_count"],
        "Total_count": mcqa_metrics["Total_count"],
        "confidence_bins": mcqa_metrics["confidence_bins"],
        "TP_class": mcqa_metrics["TP_class"],
        "Total_class": mcqa_metrics["Total_class"],
        "confidence_class": mcqa_metrics["confidence_class"],
        "cwece_per_class": {
            k: float(v) for k, v in mcqa_metrics["cwece_per_class"].items()
        },
        "timestamp": datetime.now().isoformat(),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(
        RESULTS_DIR, f"temperature_scaling_ood_{args.model_name}_results.json"
    )
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {output_path}")

    # Print final summary
    print(f"\n{'='*60}")
    print("SUMMARY: Out-of-Domain Temperature Scaling")
    print(f"{'='*60}")
    print(f"Model: {args.model_name}")
    print(f"Optimal Temperature (from Alpaca): {optimal_temp:.4f}")
    print(f"\nMCQA Test Results:")
    print(f"  Baseline ECE (T=1.0): {mcqa_metrics_no_temp['ece']:.4f}")
    print(f"  OOD Temp Scaling ECE: {mcqa_metrics['ece']:.4f}")
    print(f"  ECE Improvement: {ece_improvement:.1f}%")
    print(f"  Accuracy: {mcqa_metrics['accuracy']*100:.2f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
