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
# Block bitsandbytes import entirely
sys.modules["bitsandbytes"] = None

# Disable HuggingFace Hub validation for local files
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np

# import timm.optim.optim_factory as optim_factory
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import calm.misc as misc
from calm.engine import train_one_epoch_2level_BOME, val_one_epoch_2level_BOME
from calm.model import Logit_2level
from torch.utils.data import Dataset

# import bitsandbytes as bnb  # DISABLED
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: tensorboard not available, logging disabled")
from peft import (  # removed prepare_model_for_kbit_training and LoraModel
    get_peft_model,
    LoraConfig,
)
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

        # example: token idx of instruction+ input+response + 0(padding)
        # labels: 0(instruction + input) + token idx of response + 0(padding)
        # example_mask: True if example[i]>0 else False (position of padding)
        return example, labels, example_mask


def get_args_parser():
    parser = argparse.ArgumentParser("MAE pre-training", add_help=False)
    parser.add_argument(
        "--batch_size",
        default=8,  # 64
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=5, type=int)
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
    )  # 512

    # Optimizer parameters
    parser.add_argument(
        "--weight_decay", type=float, default=0.05, help="weight decay (default: 0.05)"
    )
    #     "--blr",
    #     type=float,
    #     default=1e-3,
    #     metavar="LR",
    #     help="base learning rate: absolute_lr = base_lr * total_batch_size / 256",
    # )
    parser.add_argument(
        "--low_lr",
        type=float,
        default=1e-1,
        metavar="LR",
        help="lower learning rate: absolute_lr = low_lr * total_batch_size / 256",
    )
    parser.add_argument(
        "--up_lr",
        type=float,
        default=1e-1,
        metavar="LR",
        help="up learning rate: absolute_lr = up_lr * total_batch_size / 256",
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
    )  # "cuda"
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


def set_ddp():
    if torch.cuda.is_available():
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def find_all_linear_names(model):
    cls = torch.nn.Linear  # Changed from bnb.nn.Linear4bit
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    if "lm_head" in lora_module_names:  # needed for 16 bit
        lora_module_names.remove("lm_head")
    return list(lora_module_names)


def main(args):
    # args.distributed = False
    if args.distributed:
        misc.init_distributed_mode(args)
    # setup_for_distributed(is_master=True)  # hack
    # set_ddp()
    # local_rank = int(os.environ.get('LOCAL_RANK', 0))

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))
    # args.rank = int(os.environ['SLURM_PROCID'])
    # args.gpu = args.rank % torch.cuda.device_count()
    device = torch.device(args.device)
    # device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    # fix the seed for reproducibility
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

    print(dataset_train)
    print(dataset_val)
    print(dataset_test)

    if args.distributed:  # args.distributed:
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

    if args.log_dir is not None and TENSORBOARD_AVAILABLE:
        # Add suffix for experiment tracking
        # If path ends with /, don't add leading underscore (e.g., ./logs/ -> ./logs/llr_0.1_ulr_0.0001)
        # Otherwise add underscore (e.g., ./logs_test -> ./logs_test_llr_0.1_ulr_0.0001)
        suffix = "llr_{}".format(args.low_lr) + "_ulr_{}".format(args.up_lr)
        if args.log_dir.endswith("/"):
            args.log_dir = args.log_dir + suffix
        else:
            args.log_dir = args.log_dir + "_" + suffix
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None
    # log_writer = None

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

    # define the model
    # model = models_llama_adapter.__dict__[args.model](args)
    print("Start loading model...")
    # quantization_config disabled
    model = AutoModelForCausalLM.from_pretrained(
        args.llama_model_path,
        torch_dtype=torch.float16,  # Use FP16
        device_map="auto",
        local_files_only=True,
    )
    # model = prepare_model_for_kbit_training(model)  # DISABLED
    model.to(device)
    model.gradient_checkpointing_enable()
    for name, param in model.named_parameters():
        param.requires_grad = False
    modules = find_all_linear_names(model)
    print(modules)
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

    # if args.lr is None:  # only base_lr is specified
    #     args.lr = args.blr * eff_batch_size / 256
    if args.low_lr is None:  # only base_lr is specified
        args.low_lr = args.low_lr * eff_batch_size / 256
    if args.up_lr is None:  # only base_lr is specified
        args.up_lr = args.up_lr * eff_batch_size / 256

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

    # following timm: set wd as 0 for bias and norm layers
    # param_groups = optim_factory.param_groups_weight_decay(model_without_ddp, args.weight_decay)
    train_optimizer = torch.optim.AdamW(
        params=model_without_ddp.parameters(),
        lr=args.low_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    for param in model.parameters():
        if param.requires_grad == False:
            print("asjfkdngfkdg")
            break
    print(train_optimizer)

    num_classes = args.num_classes
    print("num_classes of token", num_classes)
    dy = torch.ones(
        [(num_classes - 1) + 1], dtype=torch.float32, device=device, requires_grad=True
    )
    ly = torch.zeros(
        [(num_classes - 1) + 1], dtype=torch.float32, device=device, requires_grad=True
    )
    best_temp = torch.tensor(1.3731750628069737, device=device, requires_grad=True)
    # best_temp = torch.tensor([6.62204882], device=device, requires_grad=False)

    val_optimizer = torch.optim.AdamW(
        params=[{"params": dy}, {"params": ly}, {"params": best_temp}],
        lr=args.up_lr,
        betas=(0.9, 0.95),
    )
    print(val_optimizer)
    loss_scaler = NativeScaler()

    def get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        num_cycles: float = 0.5,
        last_epoch: int = -1,
    ):
        """
        Create a schedule with a learning rate that decreases following the values of the cosine function between the
        initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and the
        initial lr set in the optimizer.

        Args:
            optimizer ([`~torch.optim.Optimizer`]):
                The optimizer for which to schedule the learning rate.
            num_warmup_steps (`int`):
                The number of steps for the warmup phase.
            num_training_steps (`int`):
                The total number of training steps.
            num_periods (`float`, *optional*, defaults to 0.5):
                The number of periods of the cosine function in a schedule (the default is to just decrease from the max
                value to 0 following a half-cosine).
            last_epoch (`int`, *optional*, defaults to -1):
                The index of the last epoch when resuming training.

        Return:
            `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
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

    # load from checkpoint if resume is True
    # misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)
    train_scheduler = get_cosine_schedule_with_warmup(
        train_optimizer, 500, args.epochs * len(data_loader_train)
    )
    val_scheduler = get_cosine_schedule_with_warmup(
        val_optimizer, 500, args.epochs * len(data_loader_val)
    )
    data_loader_train = loader_to_list(data_loader_train)
    data_loader_val = loader_to_list(data_loader_val)
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()

    if args.output_dir:
        # Add suffix for experiment tracking
        # If path ends with /, don't add leading underscore (e.g., ./checkpoints/ -> ./checkpoints/llr_0.1_ulr_0.0001)
        # Otherwise add underscore (e.g., ./checkpoint_test -> ./checkpoint_test_llr_0.1_ulr_0.0001)
        suffix = "llr_{}".format(args.low_lr) + "_ulr_{}".format(args.up_lr)
        if args.output_dir.endswith("/"):
            args.output_dir = args.output_dir + suffix
        else:
            args.output_dir = args.output_dir + "_" + suffix

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    for epoch in range(args.start_epoch, args.epochs):

        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
            data_loader_val.sampler.set_epoch(epoch)

        print("start train epoch {}".format(epoch))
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
    # cleanup_ddp()


if __name__ == "__main__":

    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
