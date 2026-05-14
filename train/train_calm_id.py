"""
In-Domain Bilevel BOME Finetuning for MCQA Calibration

This script trains models using the bilevel BOME method on MCQA dataset (in-domain),
as opposed to Alpaca dataset (out-of-domain).

Key differences from finetuning_2level_BOME_fixed.py:
- Uses MCQA dataset (calibration_train for training, test_1 for validation)
- MCQA format: question + choices -> answer letter (A/B/C/D)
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

# Make calm package (under src/) importable
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

# Disable bitsandbytes to prevent CUDA compatibility issues
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
sys.modules["bitsandbytes"] = None

# Disable HuggingFace Hub validation for local files
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import string

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import calm.misc as misc
from calm.engine import train_one_epoch_2level_BOME, val_one_epoch_2level_BOME
from calm.model import Logit_2level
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


class MCQADataset(Dataset):
    """
    MCQA Calibration Dataset for in-domain training.

    Format:
    - question: The question text
    - choices: List of answer options
    - answer: Index of correct answer (0-3)

    Output format (same as Alpaca):
    - Prompt: Question + choices
    - Response: Answer letter (A/B/C/D)
    """

    def __init__(self, data_path, model_path, max_words=512, partition="train"):
        from datasets import load_dataset

        # Load MCQA dataset
        dataset = load_dataset(data_path)

        if partition == "train":
            # Use calibration_train split for training (4000 samples)
            # Split into train/val: first 3000 for train, last 1000 for val
            self.data = dataset["calibration_train"]
            self.data = self.data.select(range(min(3000, len(self.data))))
        elif partition == "val":
            # Use last 1000 of calibration_train for validation
            self.data = dataset["calibration_train"]
            total_len = len(self.data)
            start_idx = max(0, total_len - 1000)
            self.data = self.data.select(range(start_idx, total_len))
        elif partition == "test":
            # Use test_1 for testing
            self.data = dataset["test_1"]

        self.max_words = max_words
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loaded {len(self.data)} samples for {partition}")

    def __len__(self):
        return len(self.data)

    def _format_example(self, example):
        """Format MCQA example into prompt + answer format."""
        # Parse choices
        if isinstance(example["choices"], str):
            choices = re.findall(r"'([^']*)'", example["choices"])
        else:
            choices = example["choices"]

        answer_idx = int(example["answer"])
        if answer_idx >= len(choices):
            answer_idx = answer_idx % len(choices)

        # Format options
        options = {
            i: letter for i, letter in enumerate(string.ascii_uppercase[: len(choices)])
        }
        formatted_choices = "\n".join(
            [f"{options[i]}. {choice.strip()}" for i, choice in enumerate(choices)]
        )

        # Create prompt
        prompt = f"""Below is a multiple choice question. Answer with only a single letter (A, B, C, or D).

### Question:
{example['question']}

### Options:
{formatted_choices}

### Answer:"""

        # Get answer letter
        answer_letter = options[answer_idx]

        return prompt, answer_letter

    def __getitem__(self, index):
        example = self.data[index]
        prompt, answer = self._format_example(example)

        # Full example = prompt + answer
        full_text = prompt + " " + answer

        # Tokenize
        prompt_tokens = torch.tensor(
            self.tokenizer.encode(prompt, add_special_tokens=True), dtype=torch.int64
        )
        full_tokens = torch.tensor(
            self.tokenizer.encode(full_text, add_special_tokens=True), dtype=torch.int64
        )

        # Padding
        padding = self.max_words - full_tokens.shape[0]
        if padding > 0:
            full_tokens = torch.cat(
                (full_tokens, torch.zeros(padding, dtype=torch.int64) - 1)
            )
        elif padding < 0:
            full_tokens = full_tokens[: self.max_words]

        # Create labels: mask prompt tokens
        labels = copy.deepcopy(full_tokens)
        labels[: len(prompt_tokens)] = -1

        # Create masks
        example_mask = full_tokens.ge(0)
        label_mask = labels.ge(0)
        full_tokens[~example_mask] = 0
        labels[~label_mask] = 0
        example_mask = example_mask.float()

        return full_tokens, labels, example_mask


def get_args_parser():
    parser = argparse.ArgumentParser("BOME In-Domain Finetuning", add_help=False)
    parser.add_argument("--batch_size", default=8, type=int, help="Batch size per GPU")
    parser.add_argument("--epochs", default=5, type=int)
    parser.add_argument(
        "--accum_iter", default=1, type=int, help="Accumulate gradient iterations"
    )

    # Model parameters
    parser.add_argument(
        "--llama_model_path",
        default="lmsys/vicuna-7b-v1.5",
        type=str,
        help="path of model",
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
        "--weight_decay", type=float, default=0.05, help="weight decay (default: 0.05)"
    )
    parser.add_argument(
        "--low_lr", type=float, default=1e-1, metavar="LR", help="lower learning rate"
    )
    parser.add_argument(
        "--up_lr", type=float, default=1e-1, metavar="LR", help="upper learning rate"
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=0.0,
        metavar="LR",
        help="lower lr bound for cyclic schedulers",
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
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument(
        "--pin_mem", action="store_true", help="Pin CPU memory in DataLoader"
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # Distributed training parameters
    parser.add_argument(
        "--world_size", default=1, type=int, help="number of distributed processes"
    )
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument(
        "--dist_url", default="env://", help="url used to set up distributed training"
    )

    # BOME config
    parser.add_argument("--up_config_start_epoch", default=1, type=int)
    parser.add_argument("--up_config_end_epoch", default=5, type=int)
    parser.add_argument("--up_config_epoch_interval", default=1, type=int)
    parser.add_argument("--up_config_iter_interval", default=20, type=int)
    parser.add_argument("--up_config_train_batches", default=64, type=int)
    parser.add_argument("--up_config_val_batches", default=64, type=int)
    parser.add_argument("--distributed", default=False, type=bool)

    return parser


def loader_to_list(dataloader):
    batches = []
    for batch in dataloader:
        batches.append(batch)
    return batches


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

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = torch.device(args.device)

    # Fix seed
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # Load MCQA datasets
    print("Loading MCQA dataset for in-domain training...")
    dataset_train = MCQADataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="train",
    )
    dataset_val = MCQADataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="val",
    )
    dataset_test = MCQADataset(
        data_path=args.data_path,
        model_path=args.llama_model_path,
        max_words=args.max_seq_len,
        partition="test",
    )

    print(
        f"Train: {len(dataset_train)}, Val: {len(dataset_val)}, Test: {len(dataset_test)}"
    )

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
        suffix = "llr_{}".format(args.low_lr) + "_ulr_{}".format(args.up_lr)
        if args.log_dir.endswith("/"):
            args.log_dir = args.log_dir + suffix
        else:
            args.log_dir = args.log_dir + "_" + suffix
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    # Create data loaders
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

    # Load model
    print("Loading model...")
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
    print(f"LoRA modules: {modules}")

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=64,
        lora_alpha=32,
        target_modules=modules,
        lora_dropout=0.01,
    )

    model = get_peft_model(model, config)
    model = Logit_2level(model)

    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    print("base low_lr: %.2e" % (args.low_lr * 256 / eff_batch_size))
    print("actual low_lr: %.2e" % args.low_lr)
    print("base up_lr: %.2e" % (args.up_lr * 256 / eff_batch_size))
    print("actual up_lr: %.2e" % args.up_lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module

    # Setup optimizers
    train_optimizer = torch.optim.AdamW(
        params=model_without_ddp.parameters(),
        lr=args.low_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    num_classes = args.num_classes
    print("num_classes of token:", num_classes)

    dy = torch.ones(
        [(num_classes - 1) + 1], dtype=torch.float32, device=device, requires_grad=True
    )
    ly = torch.zeros(
        [(num_classes - 1) + 1], dtype=torch.float32, device=device, requires_grad=True
    )
    best_temp = torch.tensor(1.3731750628069737, device=device, requires_grad=True)

    val_optimizer = torch.optim.AdamW(
        params=[{"params": dy}, {"params": ly}, {"params": best_temp}],
        lr=args.up_lr,
        betas=(0.9, 0.95),
    )

    loss_scaler = NativeScaler()

    def get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        num_cycles: float = 0.5,
        last_epoch: int = -1,
    ):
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

    train_scheduler = get_cosine_schedule_with_warmup(
        train_optimizer, 500, args.epochs * len(data_loader_train)
    )
    val_scheduler = get_cosine_schedule_with_warmup(
        val_optimizer, 500, args.epochs * len(data_loader_val)
    )

    # Convert to list for BOME
    data_loader_train = loader_to_list(data_loader_train)
    data_loader_val = loader_to_list(data_loader_val)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()

    # Setup output directory
    if args.output_dir:
        suffix = "llr_{}".format(args.low_lr) + "_ulr_{}".format(args.up_lr)
        if args.output_dir.endswith("/"):
            args.output_dir = args.output_dir + suffix
        else:
            args.output_dir = args.output_dir + "_" + suffix

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Training loop
    for epoch in range(args.start_epoch, args.epochs):
        print(f"Start train epoch {epoch}")

        train_stats = train_one_epoch_2level_BOME(
            model,
            low_data_loader=data_loader_train,
            up_data_loader=data_loader_val,
            low_optimizer=train_optimizer,
            up_optimizer=val_optimizer,
            low_scheduler=train_scheduler,
            up_scheduler=val_scheduler,
            low_params=[dy, ly],
            up_params=[dy, ly, best_temp],
            num_classes=num_classes,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            log_writer=log_writer,
            args=args,
        )

        val_stats = val_one_epoch_2level_BOME(
            model=model,
            data_loader=data_loader_val,
            optimizer=train_optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            log_writer=log_writer,
            args=args,
            low_params=[dy, ly],
        )

        if args.output_dir and ((epoch + 1) % 100 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args,
                model=model,
                model_without_ddp=model_without_ddp,
                optimizer=train_optimizer,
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
    print("Training time {}".format(total_time_str))


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
