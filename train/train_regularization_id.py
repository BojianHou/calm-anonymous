"""
Finetuning script using the Regularization method for calibration.

This is a simple baseline that uses the calibration objective as a regularization term
in the training loss, rather than using bilevel optimization:

Loss = CrossEntropy(output, labels) - alpha * CrossEntropy(output, predicted_labels)

Where:
- alpha = regularization weight (tunable hyperparameter, default 1e-6)
- predicted_labels = argmax(output) (the model's predicted labels)

The intuition is that subtracting CE(output, predicted_labels) penalizes overconfident
predictions, encouraging better calibration without the complexity of bilevel optimization.

This differs from:
- BOME (Hypergradient): Uses implicit gradient through lower-level optimization
- Iterate: Alternates between model and hyperparameter optimization
- Regularization: Simply adds calibration term to training loss (this script)

Usage:
    python finetuning_regularization.py \
        --llama_model_path <model_path> \
        --data_path <training_data_path> \
        --output_dir <checkpoint_output_dir> \
        --lr 1e-4 \
        --alpha 1e-6 \
        --epochs 30 \
        --batch_size 32

This script can be used with any of the 5 supported models:
    - llama-7b (requires external path)
    - vicuna-7b-v1.5
    - Llama-3.1-Tulu-3-8B-DPO
    - Mistral-7B-Instruct-DPO
    - OLMo-2-1124-7B-DPO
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
# Block bitsandbytes import entirely
sys.modules["bitsandbytes"] = None

# Disable HuggingFace Hub validation for local files
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import string

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn as nn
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


class MCQADataset(Dataset):
    """MCQA Calibration Dataset for in-domain training."""

    def __init__(self, data_path, model_path, max_words=512, partition="train"):
        from datasets import load_dataset

        dataset = load_dataset(data_path)

        if partition == "train":
            self.data = dataset["calibration_train"]
            self.data = self.data.select(range(min(3000, len(self.data))))
        elif partition == "val":
            self.data = dataset["calibration_train"]
            total_len = len(self.data)
            start_idx = max(0, total_len - 1000)
            self.data = self.data.select(range(start_idx, total_len))
        elif partition == "test":
            self.data = dataset["test_1"]

        self.max_words = max_words
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"Loaded {len(self.data)} samples for {partition}")

    def __len__(self):
        return len(self.data)

    def _format_example(self, example):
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

        prompt = f"""Below is a multiple choice question. Answer with only a single letter (A, B, C, or D).

### Question:
{example['question']}

### Options:
{formatted_choices}

### Answer:"""
        answer_letter = options[answer_idx]
        return prompt, answer_letter

    def __getitem__(self, index):
        example = self.data[index]
        prompt, answer = self._format_example(example)
        full_text = prompt + " " + answer

        prompt_tokens = torch.tensor(
            self.tokenizer.encode(prompt, add_special_tokens=True), dtype=torch.int64
        )
        full_tokens = torch.tensor(
            self.tokenizer.encode(full_text, add_special_tokens=True), dtype=torch.int64
        )

        padding = self.max_words - full_tokens.shape[0]
        if padding > 0:
            full_tokens = torch.cat(
                (full_tokens, torch.zeros(padding, dtype=torch.int64) - 1)
            )
        elif padding < 0:
            full_tokens = full_tokens[: self.max_words]

        labels = copy.deepcopy(full_tokens)
        labels[: len(prompt_tokens)] = -1
        example_mask = full_tokens.ge(0)
        label_mask = labels.ge(0)
        full_tokens[~example_mask] = 0
        labels[~label_mask] = 0
        example_mask = example_mask.float()

        return full_tokens, labels, example_mask


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
):
    """
    Create a schedule with a learning rate that decreases following the values of the cosine function.
    """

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


def train_one_epoch_regularization(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    loss_scaler,
    alpha: float = 1e-6,
    log_writer=None,
    args=None,
):
    """
    Training function for regularization method with configurable alpha.

    Loss = CE(output, labels) - alpha * CE(output, predicted_labels)

    Unlike the original train_one_epoch which only runs for 20 batches,
    this function runs through all batches in the data loader.

    Args:
        model: The model to train
        data_loader: Training data loader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        epoch: Current epoch number
        loss_scaler: Loss scaler for mixed precision training
        alpha: Regularization weight for calibration term (default: 1e-6)
        log_writer: TensorBoard writer (optional)
        args: Additional arguments
    """
    c_ = nn.CrossEntropyLoss(ignore_index=0)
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

        # Get predicted labels for regularization term
        _, labels_ = torch.max(output, dim=1)

        # Compute loss with regularization:
        # Loss = CE(output, labels) - alpha * CE(output, predicted_labels)
        ce_loss = c_(output, labels)
        reg_loss = c_(output, labels_)
        c_loss = ce_loss - alpha * reg_loss

        loss = c_loss.clone()
        loss_value = loss.item()
        c_loss_value = c_loss.item()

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

        metric_logger.update(closs=c_loss_value)
        metric_logger.update(ce=ce_loss.item())
        metric_logger.update(reg=reg_loss.item())

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        misc.all_reduce_mean(loss_value)
        c_loss_value_reduce = misc.all_reduce_mean(c_loss_value)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("c_train_loss", c_loss_value_reduce, epoch_1000x)
            log_writer.add_scalar("ce_loss", ce_loss.item(), epoch_1000x)
            log_writer.add_scalar("reg_loss", reg_loss.item(), epoch_1000x)
            log_writer.add_scalar("lr", lr, epoch_1000x)

    # Gather stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def val_one_epoch_regularization(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    alpha: float = 1e-6,
    log_writer=None,
    args=None,
):
    """
    Validation function for regularization method.
    """
    c_ = nn.CrossEntropyLoss(ignore_index=0)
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
            _, labels_ = torch.max(output, dim=1)
            ce_loss = c_(output, labels)
            reg_loss = c_(output, labels_)
            c_loss = ce_loss - alpha * reg_loss

        loss_value = c_loss.item()
        c_loss_value = c_loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        metric_logger.update(closs=c_loss_value)
        metric_logger.update(ce=ce_loss.item())
        metric_logger.update(reg=reg_loss.item())

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        misc.all_reduce_mean(loss_value)
        c_loss_value_reduce = misc.all_reduce_mean(c_loss_value)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("c_val_loss", c_loss_value_reduce, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def get_args_parser():
    parser = argparse.ArgumentParser(
        "Bilevel Calibration - Regularization Baseline", add_help=False
    )
    parser.add_argument(
        "--batch_size",
        default=16,
        type=int,
        help="Batch size per GPU (same as bilevel methods for fair comparison)",
    )
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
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
        "--adapter_layer",
        type=int,
        default=1,
        metavar="LENGTH",
        help="the number of adapter layer",
    )

    parser.add_argument(
        "--adapter_len",
        type=int,
        default=10,
        metavar="LENGTH",
        help="the adapter length",
    )

    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=512,
        metavar="LENGTH",
        help="the maximum sequence length",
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

    # Regularization hyperparameter (key parameter to tune!)
    parser.add_argument(
        "--alpha",
        type=float,
        default=1e-6,
        metavar="ALPHA",
        help="Regularization weight for calibration term: Loss = CE - alpha * CE(pred). "
        "Higher alpha = stronger calibration penalty. Suggested range: 1e-4 to 1e-7",
    )

    parser.add_argument(
        "--min_lr",
        type=float,
        default=0.0,
        metavar="LR",
        help="lower lr bound for cyclic schedulers that hit 0",
    )

    parser.add_argument(
        "--warmup_epochs", type=int, default=2, metavar="N", help="epochs to warmup LR"
    )

    # Dataset parameters
    parser.add_argument(
        "--data_path",
        default="./data/mcqa_calibration_dataset",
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
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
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

    # Method identifier for organizing outputs
    parser.add_argument(
        "--method",
        default="regularization",
        type=str,
        help="Method name for output organization (default: regularization)",
    )

    return parser


def set_ddp():
    if torch.cuda.is_available():
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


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
    print("BILEVEL CALIBRATION - REGULARIZATION BASELINE")
    print("=" * 80)
    print("This method uses calibration as a regularization term in training loss:")
    print("  Loss = CE(output, labels) - alpha * CE(output, predicted_labels)")
    print(f"  Where alpha = {args.alpha} and predicted_labels = argmax(output)")
    print("=" * 80)

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    dataset_train = MCQADataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="train",
    )
    dataset_test = MCQADataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="test",
    )
    dataset_val = MCQADataset(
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
        print("Sampler_train = %s" % str(sampler_train))
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.RandomSampler(dataset_val)

    # Setup logging with method name in path (include alpha in name)
    if args.log_dir is not None and TENSORBOARD_AVAILABLE:
        suffix = f"{args.method}_lr_{args.lr}_alpha_{args.alpha}"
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
    print("alpha (regularization weight): %.2e" % args.alpha)
    print("accumulate grad iterations: %d" % args.accum_iter)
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

    for param in model.parameters():
        if param.requires_grad == False:
            print("Found frozen parameter")
            break
    print(optimizer)

    loss_scaler = NativeScaler()

    # Setup learning rate scheduler
    num_training_steps = args.epochs * len(data_loader_train)
    num_warmup_steps = args.warmup_epochs * len(data_loader_train)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps, num_training_steps
    )

    print(f"Start training for {args.epochs} epochs using REGULARIZATION method")
    print(f"  Learning rate: {args.lr}")
    print(f"  Alpha (regularization weight): {args.alpha}")
    print(f"  Batch size: {args.batch_size}")
    start_time = time.time()

    # Setup output directory with method name (include alpha in name)
    if args.output_dir:
        suffix = f"{args.method}_lr_{args.lr}_alpha_{args.alpha}"
        if args.output_dir.endswith("/"):
            args.output_dir = args.output_dir + suffix
        else:
            args.output_dir = args.output_dir + "_" + suffix

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Save hyperparameters to output directory
    with open(os.path.join(args.output_dir, "hyperparams.json"), "w") as f:
        json.dump(
            {
                "lr": args.lr,
                "alpha": args.alpha,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "weight_decay": args.weight_decay,
                "model_path": args.llama_model_path,
            },
            f,
            indent=2,
        )

    for epoch in range(args.start_epoch, args.epochs):

        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
            data_loader_val.sampler.set_epoch(epoch)

        print(f"\n{'='*60}")
        print(f"Starting epoch {epoch} using REGULARIZATION method")
        print(f"  alpha = {args.alpha}")
        print(f"{'='*60}")

        # Use the regularization training function with configurable alpha
        train_stats = train_one_epoch_regularization(
            model=model,
            data_loader=data_loader_train,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            alpha=args.alpha,
            log_writer=log_writer,
            args=args,
        )

        # Validation
        val_stats = val_one_epoch_regularization(
            model=model,
            data_loader=data_loader_val,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            alpha=args.alpha,
            log_writer=log_writer,
            args=args,
        )

        if args.output_dir and ((epoch + 1) % 10 == 0 or epoch + 1 == args.epochs):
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
    print(f"Training completed using REGULARIZATION method")
    print(f"  Alpha: {args.alpha}")
    print(f"  Learning rate: {args.lr}")
    print(f"Training time: {total_time_str}")
    print(f"{'='*60}")


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
