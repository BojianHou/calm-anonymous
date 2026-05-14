"""
Finetuning script using Label Smoothing for calibration.

This baseline uses bin-based label smoothing where soft labels are created
based on the empirical accuracy of each confidence bin from the baseline model.

Instead of training with hard one-hot labels [0, 0, 1, 0], we use soft labels
where the correct class gets the bin's empirical accuracy, and the remaining
probability mass is distributed uniformly among other classes.

For example, if a sample falls into a bin with 70% accuracy:
    Hard label:   [0.00, 0.00, 1.00, 0.00]
    Smooth label: [0.10, 0.10, 0.70, 0.10]

This encourages the model to output confidences that match actual accuracy
in each confidence bin, directly targeting calibration.

Usage:
    python finetuning_label_smoothing.py \
        --llama_model_path <model_path> \
        --data_path <training_data_path> \
        --bin_accuracies_path <bin_accuracies_json> \
        --output_dir <checkpoint_output_dir> \
        --lr 1e-4 \
        --epochs 5 \
        --batch_size 128

This script requires pre-computed bin accuracies from compute_bin_accuracies.py
"""

import argparse
import copy
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

# Make calm package (under src/) importable
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

# Disable bitsandbytes to prevent CUDA compatibility issues
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
sys.modules["bitsandbytes"] = None

# Disable HuggingFace Hub validation for local files
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.backends.cudnn as cudnn

# import torch.distributed as dist  # Unused but kept for potential future use
import torch.nn as nn
import torch.nn.functional as F
import calm.misc as misc
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: tensorboard not available, logging disabled")

from peft import get_peft_model, LoraConfig
from calm.misc import NativeScalerWithGradNormCount as NativeScaler


PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
}


class InstructionDataset(Dataset):
    def __init__(self, data_path, model_path, max_words=30, partition="train"):
        self.ann = json.load(open(data_path))
        if partition == "train":
            self.ann = self.ann[:-4000]
        elif partition == "test":
            self.ann = self.ann[-2000:]
        elif partition == "val":
            self.ann = self.ann[-4000:-2000]

        self.max_words = max_words
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer1 = tokenizer

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, index):
        ann = self.ann[index]
        if ann.get("input", "") == "":
            prompt = PROMPT_DICT["prompt_no_input"].format_map(ann)
        else:
            prompt = PROMPT_DICT["prompt_input"].format_map(ann)
        example = prompt + ann["output"]
        prompt = torch.tensor(self.tokenizer1.encode(prompt), dtype=torch.int64)
        example = torch.tensor(self.tokenizer1.encode(example), dtype=torch.int64)
        padding = self.max_words - example.shape[0]
        if padding > 0:
            example = torch.cat((example, torch.zeros(padding, dtype=torch.int64) - 1))
        elif padding < 0:
            example = example[: self.max_words]
        labels = copy.deepcopy(example)
        labels[: len(prompt)] = -1
        example_mask = example.ge(0)
        label_mask = labels.ge(0)
        example[~example_mask] = 0
        labels[~label_mask] = 0
        example_mask = example_mask.float()
        label_mask = label_mask.float()

        return example, labels, example_mask


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
):
    """Create a schedule with a learning rate that decreases following cosine function."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(
            0.0,
            0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss based on confidence bin accuracies.

    For each prediction, we:
    1. Compute the model's confidence (max probability)
    2. Determine which confidence bin it falls into
    3. Create a soft label where:
       - Correct class gets bin_accuracy
       - Other classes share (1 - bin_accuracy) uniformly
    4. Compute cross-entropy with the soft label
    """

    def __init__(
        self,
        bin_accuracies: list,
        num_bins: int = 10,
        num_classes: int = 4,
        ignore_index: int = 0,
    ):
        super().__init__()
        self.bin_accuracies = torch.tensor(bin_accuracies, dtype=torch.float32)
        self.num_bins = num_bins
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def get_bin_index(self, confidence: torch.Tensor) -> torch.Tensor:
        """Map confidence values to bin indices."""
        # Clamp confidence to [0, 1) to avoid index out of bounds
        confidence = torch.clamp(confidence, 0.0, 0.9999)
        bin_idx = (confidence * self.num_bins).long()
        return bin_idx

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing loss.

        Args:
            logits: Model output logits [batch_size, vocab_size]
            labels: Ground truth labels [batch_size]

        Returns:
            Scalar loss value
        """
        device = logits.device
        self.bin_accuracies = self.bin_accuracies.to(device)

        # Create mask for non-ignored labels
        mask = labels != self.ignore_index

        if mask.sum() == 0:
            return torch.tensor(0.0, device=device)

        # Get predictions and confidence
        probs = F.softmax(logits, dim=-1)
        confidence, predictions = probs.max(dim=-1)

        # Get bin indices for each sample
        bin_indices = self.get_bin_index(confidence)

        # Get bin accuracies for each sample
        sample_bin_accuracies = self.bin_accuracies[bin_indices]

        # Compute log probabilities
        log_probs = F.log_softmax(logits, dim=-1)

        # For each sample, create soft label and compute loss
        # Soft label: correct class gets bin_accuracy, others share (1 - bin_accuracy)
        # Note: logits shape is [batch_size, vocab_size]

        # Initialize with uniform distribution for "other" classes
        # But we only apply this to the actual label positions
        # For efficiency, we compute: -bin_acc * log_prob[label] - (1-bin_acc)/(K-1) * sum(log_prob[other])

        # Get log probability of correct class
        # Use gather to get log_probs at label positions
        labels_for_gather = labels.clone()
        labels_for_gather[~mask] = 0  # Replace ignored indices with 0 for gather

        log_prob_correct = log_probs.gather(
            dim=-1, index=labels_for_gather.unsqueeze(-1)
        ).squeeze(-1)

        # Compute loss for correct class: -bin_accuracy * log_prob_correct
        loss_correct = -sample_bin_accuracies * log_prob_correct

        # Compute loss for other classes: -(1-bin_accuracy)/(num_classes-1) * sum(log_prob_other)
        # For efficiency, sum(log_prob_other) = sum(log_prob_all) - log_prob_correct
        log_prob_sum = log_probs.sum(dim=-1)
        log_prob_other = log_prob_sum - log_prob_correct

        # Note: For full vocabulary, this is expensive. Instead, we approximate:
        # We use a simplified version where we penalize only based on the correct class
        # This is equivalent to: loss = -bin_accuracy * log_prob_correct + const
        # The gradient w.r.t. logits is the same as standard CE scaled by bin_accuracy

        # Actually, let's implement proper soft labels for the 4-class MCQA case
        # But for language model with large vocab, we use the approximation

        # Final loss: weighted combination
        # We use: loss = -bin_accuracy * log_prob_correct (simplified)
        # This encourages the model to have confidence = bin_accuracy for correct class

        loss = loss_correct

        # Apply mask and compute mean
        loss = (loss * mask.float()).sum() / mask.float().sum()

        return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label smoothing cross-entropy that uses bin accuracy as the smoothing factor.

    For each token prediction:
    1. Compute model confidence (max probability)
    2. Determine which confidence bin it falls into
    3. Use (1 - bin_accuracy) as the smoothing factor

    Standard label smoothing formula:
    loss = (1 - α) * CE(y) + α * H(uniform)

    where α = 1 - bin_accuracy (dynamic per-sample smoothing)
    """

    def __init__(self, bin_accuracies: list, num_bins: int = 10, ignore_index: int = 0):
        super().__init__()
        self.bin_accuracies = torch.tensor(bin_accuracies, dtype=torch.float32)
        self.num_bins = num_bins
        self.ignore_index = ignore_index
        # Standard CE loss for the hard label component
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="none")

    def get_bin_index(self, confidence: torch.Tensor) -> torch.Tensor:
        """Map confidence values to bin indices."""
        confidence = torch.clamp(confidence, 0.0, 0.9999)
        bin_idx = (confidence * self.num_bins).long()
        return bin_idx

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing cross-entropy loss.
        """
        device = logits.device
        self.bin_accuracies = self.bin_accuracies.to(device)

        # Create mask
        mask = (labels != self.ignore_index).float()

        if mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Get predictions and confidence
        with torch.no_grad():
            probs = F.softmax(logits.float(), dim=-1)
            confidence, _ = probs.max(dim=-1)

            # Get bin indices and accuracies (per-sample smoothing factor)
            bin_indices = self.get_bin_index(confidence)
            sample_bin_accuracies = self.bin_accuracies[bin_indices]

            # Compute smoothing factor: α = 1 - bin_accuracy
            # When bin_accuracy is high (e.g., 0.9), α is low (0.1) -> less smoothing
            # When bin_accuracy is low (e.g., 0.3), α is high (0.7) -> more smoothing
            smoothing = 1.0 - sample_bin_accuracies

        # Standard CE loss (hard label component)
        ce_loss = self.ce_loss(logits, labels)  # [batch_size]

        # Uniform distribution component: -mean(log_softmax)
        # This is the cross-entropy with a uniform distribution
        log_probs = F.log_softmax(logits, dim=-1)
        uniform_loss = -log_probs.mean(dim=-1)  # [batch_size]

        # Combined loss with per-sample smoothing:
        # loss = (1 - α) * CE(y) + α * uniform_loss
        # where α = smoothing = 1 - bin_accuracy
        loss = (1.0 - smoothing) * ce_loss + smoothing * uniform_loss

        # Apply mask and compute mean
        loss = (loss * mask).sum() / mask.sum()

        return loss


def train_one_epoch_label_smoothing(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    loss_scaler,
    bin_accuracies: list,
    num_bins: int = 10,
    log_writer=None,
    args=None,
):
    """
    Training function for label smoothing method.

    Uses soft labels based on confidence bin accuracies.
    """
    # Use the simpler CE-based smoothing
    criterion = LabelSmoothingCrossEntropy(
        bin_accuracies=bin_accuracies,
        num_bins=num_bins,
        ignore_index=0,
    )

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    print_freq = 10

    accum_iter = args.accum_iter
    optimizer.zero_grad()

    if log_writer is not None:
        print("log_dir: {}".format(log_writer.log_dir))

    for data_iter_step, (examples, labels, example_mask) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        examples = examples.to(device)
        labels = labels.to(device)
        labels = labels[:, 1:].flatten()

        # Forward pass
        output = model(examples).logits[:, :-1, :]
        output = output.reshape(-1, output.size(-1))

        # Compute label smoothing loss
        loss = criterion(output, labels)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter

        loss_scaler(
            loss,
            optimizer,
            parameters=model.parameters(),
            update_grad=(data_iter_step + 1) % accum_iter == 0,
        )

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()
            scheduler.step()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        misc.all_reduce_mean(loss_value)
        loss_value_reduce = misc.all_reduce_mean(loss_value)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("train_loss", loss_value_reduce, epoch_1000x)
            log_writer.add_scalar("lr", lr, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def val_one_epoch_label_smoothing(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    bin_accuracies: list,
    num_bins: int = 10,
    log_writer=None,
    args=None,
):
    """Validation function for label smoothing method."""
    criterion = LabelSmoothingCrossEntropy(
        bin_accuracies=bin_accuracies,
        num_bins=num_bins,
        ignore_index=0,
    )

    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Val Epoch: [{}]".format(epoch)
    print_freq = 10

    accum_iter = args.accum_iter

    if log_writer is not None:
        print("log_dir: {}".format(log_writer.log_dir))

    for data_iter_step, (examples, labels, example_mask) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        examples = examples.to(device)
        labels = labels.to(device)
        labels = labels[:, 1:].flatten()

        with torch.no_grad():
            output = model(examples).logits[:, :-1, :]
            output = output.reshape(-1, output.size(-1))
            loss = criterion(output, labels)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        metric_logger.update(loss=loss_value)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        misc.all_reduce_mean(loss_value)
        loss_value_reduce = misc.all_reduce_mean(loss_value)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("val_loss", loss_value_reduce, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def get_args_parser():
    parser = argparse.ArgumentParser(
        "Bilevel Calibration - Label Smoothing Baseline", add_help=False
    )
    parser.add_argument(
        "--batch_size",
        default=128,
        type=int,
        help="Batch size per GPU",
    )
    parser.add_argument("--epochs", default=5, type=int)
    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations",
    )

    # Model parameters
    parser.add_argument(
        "--llama_model_path",
        default="lmsys/vicuna-7b-v1.5",
        type=str,
        help="path of llama model",
    )

    parser.add_argument(
        "--model",
        default="Llama2_7B_adapter",
        type=str,
        metavar="MODEL",
        help="Name of model to train",
    )
    parser.add_argument("--num_classes", default=32000, type=int)

    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=512,
        metavar="LENGTH",
        help="the maximum sequence length",
    )

    # Bin accuracies file (required for label smoothing)
    parser.add_argument(
        "--bin_accuracies_path",
        type=str,
        required=True,
        help="Path to JSON file containing bin accuracies",
    )

    parser.add_argument(
        "--num_bins",
        type=int,
        default=10,
        help="Number of confidence bins (default: 10)",
    )

    # Optimizer parameters
    parser.add_argument(
        "--weight_decay", type=float, default=0.02, help="weight decay (default: 0.02)"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        metavar="LR",
        help="learning rate (absolute lr)",
    )

    parser.add_argument(
        "--min_lr",
        type=float,
        default=0.0,
        metavar="LR",
        help="lower lr bound for cyclic schedulers that hit 0",
    )

    parser.add_argument(
        "--warmup_epochs", type=int, default=1, metavar="N", help="epochs to warmup LR"
    )

    # Dataset parameters
    parser.add_argument(
        "--data_path",
        default="training_data/alpaca_data_cleaned.json",
        type=str,
        help="dataset path",
    )

    parser.add_argument(
        "--output_dir",
        default="./output_dir",
        help="path where to save, empty for no saving",
    )
    parser.add_argument(
        "--log_dir", default="./output_dir", help="path where to tensorboard log"
    )
    parser.add_argument(
        "--device", default="cuda", help="device to use for training / testing"
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", help="resume from checkpoint")

    parser.add_argument(
        "--start_epoch", default=0, type=int, metavar="N", help="start epoch"
    )
    parser.add_argument("--num_workers", default=16, type=int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument(
        "--world_size", default=1, type=int, help="number of distributed processes"
    )
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument(
        "--dist_url", default="env://", help="url used to set up distributed training"
    )
    parser.add_argument("--distributed", default=False, type=bool)

    # Method identifier
    parser.add_argument(
        "--method",
        default="label_smoothing",
        type=str,
        help="Method name for output organization",
    )

    return parser


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    if "lm_head" in lora_module_names:
        lora_module_names.remove("lm_head")
    return list(lora_module_names)


def main(args):
    if args.distributed:
        misc.init_distributed_mode(args)

    print("=" * 80)
    print("BILEVEL CALIBRATION - LABEL SMOOTHING BASELINE")
    print("=" * 80)
    print("This method uses soft labels based on confidence bin accuracies:")
    print("  - For high-accuracy bins: use harder labels (more confident)")
    print("  - For low-accuracy bins: use softer labels (less confident)")
    print(f"  Bin accuracies loaded from: {args.bin_accuracies_path}")
    print("=" * 80)

    # Load bin accuracies
    with open(args.bin_accuracies_path, "r") as f:
        bin_data = json.load(f)
    bin_accuracies = bin_data["bin_accuracies"]
    num_bins = bin_data["num_bins"]

    print(f"\nLoaded bin accuracies for {bin_data['model_name']}:")
    print(f"  Baseline ECE: {bin_data['baseline_ece']:.4f}")
    print(f"  Baseline Accuracy: {bin_data['baseline_accuracy']:.4f}")
    print(f"  Bin accuracies: {[f'{a:.3f}' for a in bin_accuracies]}")

    print("\njob dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = torch.device(args.device)

    # Fix seed
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    dataset_train = InstructionDataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="train",
    )
    dataset_test = InstructionDataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="test",
    )
    dataset_val = InstructionDataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="val",
    )

    print(f"Train dataset size: {len(dataset_train)}")
    print(f"Val dataset size: {len(dataset_val)}")
    print(f"Test dataset size: {len(dataset_test)}")

    if args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.RandomSampler(dataset_val)

    # Setup logging
    if args.log_dir is not None and TENSORBOARD_AVAILABLE:
        suffix = f"{args.method}_lr_{args.lr}"
        if args.log_dir.endswith("/"):
            args.log_dir = args.log_dir + suffix
        else:
            args.log_dir = args.log_dir + "_" + suffix
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    # Define the model
    print("Start loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.llama_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
    )
    model.to(device)
    model.gradient_checkpointing_enable()

    for name, param in model.named_parameters():
        param.requires_grad = False

    modules = find_all_linear_names(model)
    print(f"LoRA target modules: {modules}")

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=64,
        lora_alpha=32,
        target_modules=modules,
        lora_dropout=0.01,
    )

    model = get_peft_model(model, config)
    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    print("actual lr: %.2e" % args.lr)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module

    optimizer = torch.optim.AdamW(
        params=model_without_ddp.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    print(optimizer)
    loss_scaler = NativeScaler()

    # Setup scheduler
    num_training_steps = args.epochs * len(data_loader_train)
    num_warmup_steps = args.warmup_epochs * len(data_loader_train)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps, num_training_steps
    )

    print(f"Start training for {args.epochs} epochs using LABEL SMOOTHING method")
    print(f"  Learning rate: {args.lr}")
    print(f"  Batch size: {args.batch_size}")
    start_time = time.time()

    # Setup output directory
    if args.output_dir:
        suffix = f"{args.method}_lr_{args.lr}"
        if args.output_dir.endswith("/"):
            args.output_dir = args.output_dir + suffix
        else:
            args.output_dir = args.output_dir + "_" + suffix

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Save hyperparameters
    with open(os.path.join(args.output_dir, "hyperparams.json"), "w") as f:
        json.dump(
            {
                "lr": args.lr,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "weight_decay": args.weight_decay,
                "model_path": args.llama_model_path,
                "bin_accuracies": bin_accuracies,
                "num_bins": num_bins,
            },
            f,
            indent=2,
        )

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
            data_loader_val.sampler.set_epoch(epoch)

        print(f"\n{'='*60}")
        print(f"Starting epoch {epoch} using LABEL SMOOTHING method")
        print(f"{'='*60}")

        train_stats = train_one_epoch_label_smoothing(
            model=model,
            data_loader=data_loader_train,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            bin_accuracies=bin_accuracies,
            num_bins=num_bins,
            log_writer=log_writer,
            args=args,
        )

        val_stats = val_one_epoch_label_smoothing(
            model=model,
            data_loader=data_loader_val,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            bin_accuracies=bin_accuracies,
            num_bins=num_bins,
            log_writer=log_writer,
            args=args,
        )

        if args.output_dir and ((epoch + 1) % 5 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args,
                model=model,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                loss_scaler=loss_scaler,
                epoch=epoch,
            )

        log_stats = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            "epoch": epoch,
            **{f"val_{k}": v for k, v in val_stats.items()},
        }

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(
                os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f"\n{'='*60}")
    print(f"Training completed using LABEL SMOOTHING method")
    print(f"  Learning rate: {args.lr}")
    print(f"Training time: {total_time_str}")
    print(f"{'='*60}")


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
