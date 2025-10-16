#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import gc
import json
import shutil
import logging
import argparse
import inspect
from copy import deepcopy
from dataclasses import dataclass, field

import torch
from safetensors.torch import save_file

# ---- Your project imports (adjust paths/names if needed) ----
from modeling.autoencoder import load_ae
from modeling.bagel import (
    BagelConfig, Bagel,
    Qwen2Config, Qwen2ForCausalLM,
    SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from data.data_utils import add_special_tokens

# ----------------- Args -----------------

@dataclass
class ModelArguments:
    model_path: str = field(default="./BAGEL-7B-MoT/weights")
    llm_path: str = field(default="hf/Qwen2.5-0.5B-Instruct/")
    layer_module: str = field(default="Qwen2MoTDecoderLayer")
    llm_qk_norm: bool = field(default=True)
    tie_word_embeddings: bool = field(default=False)
    vae_path: str = field(default="flux/vae/ae.safetensors")
    vit_path: str = field(default="hf/siglip-so400m-14-980-flash-attn2-navit/")
    max_latent_size: int = field(default=32)
    latent_patch_size: int = field(default=2)
    vit_patch_size: int = field(default=14)
    vit_max_num_patch_per_side: int = field(default=70)
    connector_act: str = field(default="gelu_pytorch_tanh")
    interpolate_pos: bool = field(default=False)
    vit_select_layer: int = field(default=-2)
    vit_rope: bool = field(default=False)

@dataclass
class TrainingArguments:
    visual_gen: bool = field(default=True)
    visual_und: bool = field(default=True)
    freeze_und: bool = field(default=False)
    finetune_from_hf: bool = field(default=False)

@dataclass
class ExportArguments:
    distcp_dir: str = field(metadata={"help": "includes .metadata and __*_*.distcp files"})
    output: str = field(metadata={"help": "output .safetensors file"})
    save_dtype: str = field(default="bf16", metadata={"help": "bf16 | float32"})
    pop_pos_embeds: bool = field(default=False, metadata={"help": "pop position embeddings and related keys"})

# ----------------- Utils -----------------

def setup_logger():
    logger = logging.getLogger("merge_distcp")
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[merge] %(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(h)
    return logger

def _init_single_process_group():
    import torch.distributed as dist
    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29521")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)

def build_bagel(model_args: ModelArguments, train_args: TrainingArguments):
    if train_args.finetune_from_hf:
        llm_config = Qwen2Config.from_json_file(os.path.join(model_args.model_path, "llm_config.json"))
    else:
        llm_config = Qwen2Config.from_pretrained(model_args.llm_path)
    llm_config.layer_module = model_args.layer_module
    llm_config.qk_norm = model_args.llm_qk_norm
    llm_config.tie_word_embeddings = model_args.tie_word_embeddings
    llm_config.freeze_und = train_args.freeze_und

    language_model = (Qwen2ForCausalLM(llm_config)
                      if train_args.finetune_from_hf
                      else Qwen2ForCausalLM.from_pretrained(model_args.llm_path, config=llm_config))

    vit_config = None
    vit_model = None
    if train_args.visual_und:
        if train_args.finetune_from_hf:
            vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_args.model_path, "vit_config.json"))
        else:
            vit_config = SiglipVisionConfig.from_pretrained(model_args.vit_path)
        vit_config.num_hidden_layers = vit_config.num_hidden_layers + 1 + model_args.vit_select_layer
        vit_config.rope = model_args.vit_rope

        vit_model = (SiglipVisionModel(vit_config)
                     if train_args.finetune_from_hf
                     else SiglipVisionModel.from_pretrained(model_args.vit_path, config=vit_config))

    vae_config = None
    if train_args.visual_gen:
        _, vae_config = load_ae(
            local_path=os.path.join(model_args.model_path, "ae.safetensors")
            if train_args.finetune_from_hf else model_args.vae_path
        )

    cfg = BagelConfig(
        visual_gen=train_args.visual_gen,
        visual_und=train_args.visual_und,
        llm_config=llm_config,
        vit_config=vit_config if train_args.visual_und else None,
        vae_config=vae_config if train_args.visual_gen else None,
        latent_patch_size=model_args.latent_patch_size,
        max_latent_size=model_args.max_latent_size,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        connector_act=model_args.connector_act,
        interpolate_pos=model_args.interpolate_pos,
        timestep_shift=1.0,
    )
    model = Bagel(language_model, vit_model if train_args.visual_und else None, cfg)

    if train_args.visual_und:
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    return model

def prepare_tokenizer_and_resize(model: Bagel, model_args: ModelArguments, train_args: TrainingArguments, logger: logging.Logger):
    tok_from = (model_args.model_path if train_args.finetune_from_hf else model_args.llm_path)
    tokenizer = Qwen2Tokenizer.from_pretrained(tok_from)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)
        logger.info(f"Resized token embeddings to {len(tokenizer)} (added {num_new_tokens} special tokens).")

def pop_keys(sd: dict):
    # 可按需精简：例如去掉位置编码、rope cache、优化器痕迹等
    drop = []
    for k in list(sd.keys()):
        if any(s in k for s in ["position_embeddings", "pos_embed", "rope.freqs_cached"]):
            drop.append(k)
    for k in drop:
        sd.pop(k, None)

def cast_dtype(sd: dict, save_dtype: str):
    want_bf16 = save_dtype.lower() in ["bf16", "bfloat16"]
    want_fp32 = save_dtype.lower() in ["fp32", "float32"]
    if not (want_bf16 or want_fp32):
        return
    for k, t in list(sd.items()):
        if torch.is_tensor(t) and t.is_floating_point():
            sd[k] = t.to(torch.bfloat16 if want_bf16 else torch.float32)

# ----------------- Load DCP -----------------

def load_distcp_into_state_dict(target_sd: dict, distcp_dir: str, logger: logging.Logger):
    from torch.distributed.checkpoint import FileSystemReader
    reader = FileSystemReader(distcp_dir)

    # Prefer new API if available: load(..., no_dist=True)
    try:
        from torch.distributed.checkpoint import load as tdc_load
        params = set(inspect.signature(tdc_load).parameters.keys())
        if "no_dist" in params:
            logger.info("Using torch.distributed.checkpoint.load(..., no_dist=True)")
            tdc_load(target_sd, storage_reader=reader, no_dist=True)
            return
        else:
            logger.info("torch.distributed.checkpoint.load() without no_dist -> init single-process group.")
            _init_single_process_group()
            tdc_load(target_sd, storage_reader=reader)
            return
    except Exception as e:
        logger.warning(f"TDC load() failed with: {e}. Falling back to load_state_dict().")

    # Older fallback
    from torch.distributed.checkpoint import load_state_dict as tdc_load_state_dict
    _init_single_process_group()
    tdc_load_state_dict(target_sd, reader)

# ----------------- Main -----------------

def main():
    parser = argparse.ArgumentParser()
    # Split args into the three groups for convenience
    # (You can expose only what you need.)
    # Basic:
    parser.add_argument("--distcp_dir", required=True, help="input includes .metadata and __*_*.distcp files")
    parser.add_argument("--output", required=True, help="output .safetensors file")
    parser.add_argument("--save_dtype", default="bf16", choices=["bf16","bfloat16","fp32","float32"])
    parser.add_argument("--finetune_from_hf", action="store_true", help="whether the original model is from HuggingFace")
    # Model options (trim as needed)
    parser.add_argument("--llm_path", default="hf/Qwen2.5-0.5B-Instruct/")
    parser.add_argument("--vit_path", default="hf/siglip-so400m-14-980-flash-attn2-navit/")
    parser.add_argument("--vae_path", default="flux/vae/ae.safetensors")
    parser.add_argument("--model_path", default="/capstor/scratch/cscs/bchen/BAGEL/models/BAGEL-7B-MoT")
    parser.add_argument("--visual_gen", action="store_true", default=True)
    parser.add_argument("--visual_und", action="store_true", default=False)
    parser.add_argument("--freeze_und", action="store_true", default=False)
    parser.add_argument("--pop_pos_embeds", action="store_true", default=False)

    args = parser.parse_args()
    logger = setup_logger()

    distcp_dir = args.distcp_dir
    meta = os.path.join(distcp_dir, ".metadata")
    if not os.path.exists(meta):
        raise FileNotFoundError(f"Missing .metadata in {distcp_dir} (need distcp output dir)")

    logger.info(f"Reading shards from: {distcp_dir}")

    model_args = ModelArguments(
        model_path=args.model_path,
        llm_path=args.llm_path,
        vae_path=args.vae_path,
        vit_path=args.vit_path,
    )
    train_args = TrainingArguments(
        visual_gen=args.visual_gen,
        visual_und=args.visual_und,
        freeze_und=args.freeze_und,
        finetune_from_hf=args.finetune_from_hf,
    )

    # Build skeleton model and template state dict
    model = build_bagel(model_args, train_args)
    model.eval()
    prepare_tokenizer_and_resize(model, model_args, train_args, logger)
    target_sd = deepcopy(model.state_dict())  # template for keys/shapes

    # Load DCP shards into template
    load_distcp_into_state_dict(target_sd, distcp_dir, logger)
    logger.info(f"Loaded {len(target_sd)} tensors from distcp directory.")

    # Optional cleanup
    if args.pop_pos_embeds:
        pop_keys(target_sd)

    # Cast and save to safetensors
    cast_dtype(target_sd, args.save_dtype)
    save_file(target_sd, args.output)
    logger.info(f"Saved merged file: {args.output} (dtype={args.save_dtype})")

    # tidy
    del target_sd, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()