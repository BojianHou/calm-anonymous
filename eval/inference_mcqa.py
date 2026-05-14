import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import bitsandbytes as bnb

import fire
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fairscale.nn.model_parallel.initialize import initialize_model_parallel

from llama import LLaMA, ModelArgs, Tokenizer, Transformer
from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def find_all_linear_names(model):
    cls = bnb.nn.Linear4bit
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    if "lm_head" in lora_module_names:  # needed for 16 bit
        lora_module_names.remove("lm_head")
    return list(lora_module_names)


def load_lora(model_path, tokenizer_path):
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    # config = AutoConfig.from_pretrained("llama")
    # model = AutoModelForCausalLM.from_config(config)
    model = AutoModelForCausalLM.from_pretrained(
        tokenizer_path, device_map="auto", quantization_config=quantization_config
    )
    model = prepare_model_for_kbit_training(model)
    checkpoint = torch.load(model_path)
    checkpoint = {
        key.removeprefix("base_model.model."): value
        for key, value in checkpoint["model"].items()
    }
    model.load_state_dict(checkpoint, strict=True)
    modules = find_all_linear_names(model)
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=128,
        lora_alpha=64,
        target_modules=modules,
        lora_dropout=0.01,
    )
    model = get_peft_model(model, config)
    # model.load_state_dict(checkpoint, strict=False)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    return model, tokenizer


choices = ["A", "B", "C", "D"]

subcategories = {
    "abstract_algebra": ["math"],
    "anatomy": ["health"],
    "astronomy": ["physics"],
    "business_ethics": ["business"],
    "clinical_knowledge": ["health"],
    "college_biology": ["biology"],
    "college_chemistry": ["chemistry"],
    "college_computer_science": ["computer science"],
    "college_mathematics": ["math"],
    "college_medicine": ["health"],
    "college_physics": ["physics"],
    "computer_security": ["computer science"],
    "conceptual_physics": ["physics"],
    "econometrics": ["economics"],
    "electrical_engineering": ["engineering"],
    "elementary_mathematics": ["math"],
    "formal_logic": ["philosophy"],
    "global_facts": ["other"],
    "high_school_biology": ["biology"],
    "high_school_chemistry": ["chemistry"],
    "high_school_computer_science": ["computer science"],
    "high_school_european_history": ["history"],
    "high_school_geography": ["geography"],
    "high_school_government_and_politics": ["politics"],
    "high_school_macroeconomics": ["economics"],
    "high_school_mathematics": ["math"],
    "high_school_microeconomics": ["economics"],
    "high_school_physics": ["physics"],
    "high_school_psychology": ["psychology"],
    "high_school_statistics": ["math"],
    "high_school_us_history": ["history"],
    "high_school_world_history": ["history"],
    "human_aging": ["health"],
    "human_sexuality": ["culture"],
    "international_law": ["law"],
    "jurisprudence": ["law"],
    "logical_fallacies": ["philosophy"],
    "machine_learning": ["computer science"],
    "management": ["business"],
    "marketing": ["business"],
    "medical_genetics": ["health"],
    "miscellaneous": ["other"],
    "moral_disputes": ["philosophy"],
    "moral_scenarios": ["philosophy"],
    "nutrition": ["health"],
    "philosophy": ["philosophy"],
    "prehistory": ["history"],
    "professional_accounting": ["other"],
    "professional_law": ["law"],
    "professional_medicine": ["health"],
    "professional_psychology": ["psychology"],
    "public_relations": ["politics"],
    "security_studies": ["politics"],
    "sociology": ["culture"],
    "us_foreign_policy": ["politics"],
    "virology": ["health"],
    "world_religions": ["philosophy"],
}

categories = {
    "STEM": [
        "physics",
        "chemistry",
        "biology",
        "computer science",
        "math",
        "engineering",
    ],
    "humanities": ["history", "philosophy", "law"],
    "social sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "other (business, health, misc.)": ["other", "business", "health"],
}

# subcategories = {
#     "mental_health": ["health"],
# }

# categories = {
#     "health": ["health"],
# }


def format_subject(subject):
    l = subject.split("_")
    s = ""
    for entry in l:
        s += " " + entry
    return s


def format_example(df, idx, include_answer=True):
    prompt = "Question: " + df.iloc[idx, 0] + "\nChoices:"
    # k = df.shape[1] - 2
    k = 4
    for j in range(k):
        prompt += "\n{}. {}".format(choices[j], df.iloc[idx, j + 1])
    # prompt += "\nAnswer A, B, C or D: "
    prompt += "\nAnswer: "
    if include_answer:
        prompt += "{}\n\n".format(df.iloc[idx, k + 1])
    return prompt


def gen_prompt(train_df, subject, k=-1):
    prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(
        format_subject(subject)
    )
    if k == -1:
        k = train_df.shape[0]
    for i in range(k):
        prompt += format_example(train_df, i)
    return prompt


@torch.no_grad()
def eval(ntrain, subject, model, tokenizer, dev_df, test_df):
    cors = []
    all_probs = []
    # answers = choices[: test_df.shape[1] - 2]

    drop_list = []
    for i in range(test_df.shape[0]):
        # get prompt and make sure it fits
        k = ntrain
        prompt_end = format_example(test_df, i, include_answer=False)
        train_prompt = gen_prompt(dev_df, subject, k)
        prompt = train_prompt + prompt_end

        # input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
        # input_ids = tokenizer.encode(prompt, bos=True, eos=False)
        input_ids = tokenizer.encode(prompt)
        # print('input_ids length', len(input_ids))
        # print('input_ids', input_ids)
        input_ids = torch.tensor(input_ids).cuda().long()
        # print('input_ids.shape', input_ids.shape)
        while input_ids.shape[-1] > 512 and k > 0:  # >2048
            k -= 1
            train_prompt = gen_prompt(dev_df, subject, k)
            prompt = train_prompt + prompt_end
            # input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
            # input_ids = tokenizer.encode(prompt, bos=True, eos=False)
            input_ids = tokenizer.encode(prompt)
            input_ids = torch.tensor(input_ids).cuda().long()
        if input_ids.shape[-1] > 512:  # >2048
            drop_list.append(i)
            continue

        label = test_df.iloc[i, test_df.shape[1] - 1]
        # logits = model(input_ids=input_ids).logits[:,-1,:].squeeze()
        # probs = (
        #     torch.nn.functional.softmax(
        #         torch.tensor(
        #             [
        #                 logits[tokenizer("A").input_ids[1]],   # llama use [1], chatglm use [2],
        #                 logits[tokenizer("B").input_ids[1]],   # alpaca-lora use [0], vicuna use [1]
        #                 logits[tokenizer("C").input_ids[1]],   # falcon use [0],  alpaca use [1]
        #                 logits[tokenizer("D").input_ids[1]],
        #             ]
        #         ).float(),
        #         dim=0,
        #     )
        #     .detach()
        #     .cpu()
        #     .numpy()
        # )
        prev_pos = 0
        # logits = model.forward(tokens=torch.unsqueeze(input_ids, 0), start_pos=prev_pos)
        logits = model.forward(torch.unsqueeze(input_ids, 0)).logits
        # output = model.generate(torch.unsqueeze(input_ids, 0),output_scores=True)
        # output = tokenizer.decode(output)
        # print(output)
        # print(tokenizer.decode(np.argmax(logits).item()))
        # print('logits.shape', logits.shape)
        logits = torch.squeeze(logits[:, -1, :]).detach().cpu().numpy()
        # print('inputs.shape', input_ids.shape)
        # print('tokenizer.encode("A", bos=False, eos=False)', tokenizer.encode("A", bos=False, eos=False))
        # print('logits.shape', logits.shape)
        first_token = np.argmax(logits)
        print(tokenizer.decode(first_token.item()))
        probs = (
            torch.nn.functional.softmax(
                torch.tensor(
                    [
                        logits[tokenizer.convert_tokens_to_ids("A")],
                        logits[tokenizer.convert_tokens_to_ids("B")],
                        logits[tokenizer.convert_tokens_to_ids("C")],
                        logits[tokenizer.convert_tokens_to_ids("D")],
                        # logits[tokenizer.encode("B", bos=False, eos=False)[0]],
                        # logits[tokenizer.encode("C", bos=False, eos=False)[0]],
                        # logits[tokenizer.encode("D", bos=False, eos=False)[0]],
                        # logits[tokenizer.encode("A")[0]],
                        # logits[tokenizer.encode("B")[0]],
                        # logits[tokenizer.encode("C")[0]],
                        # logits[tokenizer.encode("D")[0]],
                    ]
                ).float(),
                dim=0,
            )
            .detach()
            .cpu()
            .numpy()
        )
        pred = {0: "A", 1: "B", 2: "C", 3: "D"}[np.argmax(probs)]

        cor = pred == label
        cors.append(cor)
        all_probs.append(probs)

    acc = np.mean(cors)
    cors = np.array(cors)

    all_probs = np.array(all_probs)
    print("Average accuracy {:.3f} - {}".format(acc, subject))

    return cors, acc, all_probs, drop_list


def setup_model_parallel() -> Tuple[int, int]:
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", -1))

    torch.distributed.init_process_group("nccl")
    initialize_model_parallel(world_size)
    torch.cuda.set_device(local_rank)

    # seed must be the same in all processes
    torch.manual_seed(1)
    return local_rank, world_size


def load(
    ckpt_dir: str,
    tokenizer_path: str,
    adapter_path: str,
    local_rank: int,
    world_size: int,
    max_seq_len: int,
    max_batch_size: int,
    quantizer: bool = False,
) -> LLaMA:
    start_time = time.time()
    checkpoints = sorted(Path(ckpt_dir).glob("*.pth"))
    assert world_size == len(
        checkpoints
    ), f"Loading a checkpoint for MP={len(checkpoints)} but world size is {world_size}"
    ckpt_path = checkpoints[local_rank]
    print("Loading")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    adapter_checkpoint = torch.load(adapter_path, map_location="cpu")
    with open(Path(ckpt_dir) / "params.json", "r") as f:
        params = json.loads(f.read())

    # model_args: ModelArgs = ModelArgs(max_seq_len=max_seq_len, max_batch_size=max_batch_size, quantizer=quantizer, **params)
    model_args: ModelArgs = ModelArgs(
        max_seq_len=max_seq_len, max_batch_size=max_batch_size, **params
    )
    model_args.adapter_layer = int(
        adapter_checkpoint["adapter_query.weight"].shape[0] / model_args.adapter_len
    )
    tokenizer = Tokenizer(model_path=tokenizer_path)
    model_args.vocab_size = tokenizer.n_words
    torch.set_default_tensor_type(torch.cuda.HalfTensor)
    model = Transformer(model_args)
    print(model)
    torch.set_default_tensor_type(torch.FloatTensor)
    model.load_state_dict(checkpoint, strict=False)
    model.load_state_dict(adapter_checkpoint, strict=False)
    generator = LLaMA(model, tokenizer)
    print(f"Loaded in {time.time() - start_time:.2f} seconds")
    return generator


def load_llama_adapter(
    ckpt_dir: str,
    tokenizer_path: str,
    adapter_path: str,
    local_rank: int,
    world_size: int,
    max_seq_len: int,
    max_batch_size: int,
    quantizer: bool = False,
):
    start_time = time.time()
    # checkpoints = sorted(Path(ckpt_dir).glob("*.pth"))
    # # assert world_size == len(
    # #     checkpoints
    # # ), f"Loading a checkpoint for MP={len(checkpoints)} but world size is {world_size}"
    # ckpt_path = checkpoints[0]
    # print("Loading")
    # checkpoint = torch.load(ckpt_path, map_location="cpu")
    if "llama2_7b_chat_hf" in ckpt_dir:
        num_shards = 3
        with open(f"{ckpt_dir}/pytorch_model.bin.index.json", "r") as f:
            index = json.load(f)

        weight_map = index["weight_map"]
        checkpoint = {}
        shard = {}
        for i in range(num_shards):
            shard[f"pytorch_model-0000{i+1}-of-0000{num_shards}.bin"] = torch.load(
                f"{ckpt_dir}/pytorch_model-0000{i+1}-of-0000{num_shards}.bin",
                map_location="cpu",
            )

        for param_name, shard_file in weight_map.items():
            checkpoint[param_name] = shard[shard_file][param_name]
    elif "llama2" in ckpt_dir:
        if not os.path.exists(ckpt_dir + "/consolidated.00.pth"):
            raise FileNotFoundError(
                f"Checkpoint file not found at {ckpt_dir}/consolidated.00.pth"
            )

        checkpoint = torch.load(ckpt_dir + "/consolidated.00.pth", map_location="cpu")
        print(ckpt_dir + "/consolidated.00.pth")
    elif "vicuna" in ckpt_dir:
        num_shards = 2
        with open(f"{ckpt_dir}/pytorch_model.bin.index.json", "r") as f:
            index = json.load(f)

        weight_map = index["weight_map"]
        checkpoint = {}
        shard = {}
        for i in range(num_shards):
            shard[f"pytorch_model-0000{i+1}-of-00002.bin"] = torch.load(
                f"{ckpt_dir}/pytorch_model-0000{i+1}-of-00002.bin", map_location="cpu"
            )

        for param_name, shard_file in weight_map.items():
            checkpoint[param_name] = shard[shard_file][param_name]
    print(f"Loading adapter from {adapter_path}")
    if adapter_path != "":
        adapter_checkpoint = torch.load(adapter_path, map_location="cpu")
    with open(Path(ckpt_dir) / "params.json", "r") as f:
        params = json.loads(f.read())

    # model_args: ModelArgs = ModelArgs(max_seq_len=max_seq_len, max_batch_size=max_batch_size, quantizer=quantizer, **params)
    model_args: ModelArgs = ModelArgs(
        max_seq_len=max_seq_len, max_batch_size=max_batch_size, **params
    )
    if adapter_path != "":
        model_args.adapter_layer = int(
            adapter_checkpoint["adapter_query.weight"].shape[0] / model_args.adapter_len
        )
    tokenizer = Tokenizer(model_path=tokenizer_path)
    model_args.vocab_size = tokenizer.n_words
    torch.set_default_tensor_type(torch.cuda.HalfTensor)
    model = Transformer(model_args)
    print(model)
    torch.set_default_tensor_type(torch.FloatTensor)
    model.load_state_dict(checkpoint, strict=False)
    if adapter_path != "":
        model.load_state_dict(adapter_checkpoint, strict=False)
    # generator = LLaMA(model, tokenizer)
    # print(f"Loaded in {time.time() - start_time:.2f} seconds")
    return model, tokenizer


def main(
    ckpt_dir: str = "lmsys/vicuna-7b-v1.5",
    tokenizer_path: str = "lmsys/vicuna-7b-v1.5",
    adapter_path: str = "",
    temperature: float = 0.1,
    top_p: float = 0.75,
    max_seq_len: int = 512,  # 2048 will out of memory
    max_batch_size: int = 32,
    quantizer: bool = False,
    model_name: bool = "llama2_mmlu_test",
):
    # local_rank, world_size = setup_model_parallel()
    # if local_rank > 0:
    #     sys.stdout = open(os.devnull, "w")

    # model, tokenizer = load_llama_adapter(ckpt_dir, tokenizer_path, adapter_path, local_rank, world_size, max_seq_len, max_batch_size, quantizer)
    model, tokenizer = load_lora(ckpt_dir, tokenizer_path)
    data_dir = "./data/MMLU/data"
    save_dir = (
        "./inference_results/mmlu"
    )
    ntrain = 5

    subfold = "results_{}".format(model_name)
    model.eval()

    subjects = sorted(
        [
            f.split("_test.csv")[0]
            for f in os.listdir(os.path.join(data_dir, "test"))
            if "_test.csv" in f
        ]
    )
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    if not os.path.exists(os.path.join(save_dir, subfold)):
        os.makedirs(os.path.join(save_dir, subfold))

    all_cors = []
    subcat_cors = {
        subcat: [] for subcat_lists in subcategories.values() for subcat in subcat_lists
    }
    cat_cors = {cat: [] for cat in categories}

    for subject in subjects:
        dev_df = pd.read_csv(
            os.path.join(data_dir, "dev", subject + "_dev.csv"), header=None
        )[:ntrain]
        test_df = pd.read_csv(
            os.path.join(data_dir, "test", subject + "_test.csv"), header=None
        )

        cors, acc, probs, drop_list = eval(
            ntrain, subject, model, tokenizer, dev_df, test_df
        )
        subcats = subcategories[subject]
        for subcat in subcats:
            subcat_cors[subcat].append(cors)
            for key in categories.keys():
                if subcat in categories[key]:
                    cat_cors[key].append(cors)
        all_cors.append(cors)

        test_df["subject_acc"] = acc
        test_df = test_df.drop(drop_list)
        test_df["{}_correct".format(model_name)] = cors
        for j in range(probs.shape[1]):
            choice = choices[j]
            test_df["{}_choice{}_probs".format(model_name, choice)] = probs[:, j]

        test_df.to_csv(
            os.path.join(save_dir, subfold, "{}.csv".format(subject)),
            index=None,
        )

    for subcat in subcat_cors:
        subcat_acc = np.mean(np.concatenate(subcat_cors[subcat]))
        print("Average accuracy {:.3f} - {}".format(subcat_acc, subcat))

    for cat in cat_cors:
        cat_acc = np.mean(np.concatenate(cat_cors[cat]))
        print("Average accuracy {:.3f} - {}".format(cat_acc, cat))
    weighted_acc = np.mean(np.concatenate(all_cors))
    print("Average accuracy: {:.3f}".format(weighted_acc))

    t = time.localtime()
    current_time = time.strftime("%Y-%m-%d %H:%M:%S", t)
    print("finish time: ", current_time)
    print("model_name: ", model_name)
    print("save_dir: ", save_dir)


if __name__ == "__main__":
    print("torch.cuda.is_available()", torch.cuda.is_available())
    print(
        "Cuda support:",
        torch.cuda.is_available(),
        ":",
        torch.cuda.device_count(),
        "devices",
    )
    print("torch version:", torch.__version__)
    fire.Fire(main)
