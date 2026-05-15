"""Fine-tune a local Llama-3.2-1B-Instruct model with LoRA (PEFT) + TRL's SFTTrainer.

Usage
-----
    # Fresh LoRA fine-tune over the wiki corpus.
    python fine_tune.py

    # Continue training the SAME LoRA adapter on the songs corpus, without
    # ever touching the wiki articles again. The adapter from the previous
    # run is loaded as trainable, then trained for a few more epochs on the
    # songs and saved to a fresh output directory.
    python fine_tune.py \
        --train-data-dir text_files/songs \
        --resume-from-adapter outputs/llama-3.2-1b-instruct-finetuned/adapter \
        --output-dir outputs/llama-3.2-1b-instruct-finetuned-songs \
        --num-train-epochs 3

Edit the constants in the CONFIG section below to change defaults; the
CLI flags above override them per-run.

Expected training data format
-----------------------------
A directory of plain-text files (``*.txt``). Each file becomes one training
sample. The filename (without extension) is treated as the article title:
underscores are replaced with spaces and the title is prepended to the file
contents, separated by a blank line. For example:

    Köln_(Stadt).txt   -->   "Köln (Stadt)\\n\\n<file contents>"

This is continued-pretraining-style raw-text training (no chat template),
which is what you want when adapting the base model to a new language or
domain such as the Kölsch Wikipedia corpus produced by
``scrape_ksh_wikipedia.py`` or the song corpus produced by
``scrape_ksh_songs.py``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

# --------------------------------------------------------------------------- #
# CONFIG — edit these paths / hyperparameters for your environment             #
# --------------------------------------------------------------------------- #


@dataclass
class FineTuneConfig:
    # --- Paths ---------------------------------------------------------------
    # Local path to the Llama-3.2-1B-Instruct checkpoint (HF format directory).
    model_path: str = "meta-llama/Llama-3.2-1B-Instruct"

    # Directory containing the training corpus as ``*.txt`` files (one
    # article per file). Defaults to the ``text_files/wiki`` folder produced
    # by ``scrape_ksh_wikipedia.py`` sitting next to this script.
    train_data_dir: str = str(Path(__file__).resolve().parent / "text_files" / "wiki")

    # Optional held-out validation directory (same .txt-per-article layout).
    # Leave as None to auto-split a fraction of the training corpus instead.
    eval_data_dir: str | None = None

    # Where the LoRA adapter and merged model are written.
    output_dir: str = "./outputs/llama-3.2-1b-instruct-finetuned"

    # If set, load this LoRA adapter directory and continue training it
    # (instead of initialising a fresh adapter from `lora_*` config). Pair
    # this with a fresh ``output_dir`` so you don't overwrite the adapter
    # checkpoint you're starting from.
    resume_from_adapter: str | None = None

    # --- Training hyperparameters -------------------------------------------
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8  # effective batch = 16
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_length: int = 2048  # was `max_seq_length` in older TRL versions
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    eval_split_ratio: float = 0.05  # used only when eval_data_dir is None
    seed: int = 42

    # --- LoRA ---------------------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # --- Quantisation / precision -------------------------------------------
    # 4-bit QLoRA shrinks VRAM further; set to False for full bf16 LoRA.
    use_4bit: bool = False
    bf16: bool = True
    fp16: bool = False

    # --- Misc ---------------------------------------------------------------
    # Merge the LoRA adapter back into the base weights at the end and save
    # a standalone model alongside the adapter.
    merge_and_save: bool = True
    gradient_checkpointing: bool = True
    report_to: str = "none"  # "mlflow", "tensorboard", "wandb", "none"


CFG = FineTuneConfig()


# --------------------------------------------------------------------------- #
# Data loading                                                                 #
# --------------------------------------------------------------------------- #


def _title_from_filename(path: Path) -> str:
    """Reconstruct the article title from a filename produced by the scraper.

    The scraper replaces spaces with underscores when it writes files to
    disk, so reversing that gets us most titles back verbatim.
    """
    return path.stem.replace("_", " ")


def build_dataset(directory: str | Path) -> Dataset:
    """Load every ``*.txt`` file under ``directory`` as a training sample.

    For each file the title (filename with underscores replaced by spaces)
    is prepended to the file's text, separated by a blank line:

        "<title>\\n\\n<file contents>"
    """
    folder = Path(directory)
    if not folder.exists():
        raise FileNotFoundError(f"Training data directory not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Training data path is not a directory: {folder}")

    rows: list[dict[str, str]] = []
    for path in sorted(folder.glob("*.txt")):
        body = path.read_text(encoding="utf-8").strip()
        if not body:
            continue
        title = _title_from_filename(path)
        rows.append({"text": f"{title}\n\n{body}"})

    if not rows:
        raise ValueError(f"No non-empty .txt files found in {folder}")

    return Dataset.from_list(rows)


# --------------------------------------------------------------------------- #
# Model loading                                                                #
# --------------------------------------------------------------------------- #


def load_model_and_tokenizer(cfg: FineTuneConfig) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    quantization_config = None
    if cfg.use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    dtype = torch.bfloat16 if cfg.bf16 else (torch.float16 if cfg.fp16 else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        dtype=dtype,
        quantization_config=quantization_config,
        device_map="auto",
    )

    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing
        )
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if cfg.resume_from_adapter:
        adapter_path = Path(cfg.resume_from_adapter).expanduser().resolve()
        if not adapter_path.exists():
            raise FileNotFoundError(f"resume_from_adapter not found: {adapter_path}")
        print(f"[fine_tune] Continuing from adapter: {adapter_path}")
        # ``is_trainable=True`` makes the LoRA weights require_grad so
        # SFTTrainer keeps updating them; without it the adapter is loaded
        # frozen and only the (zero) base would train.
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)

    return model, tokenizer


# --------------------------------------------------------------------------- #
# Main                                                                          #
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--train-data-dir",
        type=str,
        default=None,
        help="Override CFG.train_data_dir, e.g. text_files/songs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override CFG.output_dir. Use a fresh dir when continuing training.",
    )
    parser.add_argument(
        "--resume-from-adapter",
        type=str,
        default=None,
        help=(
            "Path to an existing LoRA adapter directory (the ``adapter/`` "
            "folder produced by a previous run). When set, the script keeps "
            "the previous adapter weights and continues training them on the "
            "new corpus instead of starting from a fresh LoRA."
        ),
    )
    parser.add_argument(
        "--num-train-epochs",
        type=int,
        default=None,
        help="Override CFG.num_train_epochs (often you want fewer epochs for the songs corpus).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override CFG.learning_rate (often a smaller LR is better when continuing).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CFG
    if args.train_data_dir is not None:
        cfg.train_data_dir = args.train_data_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.resume_from_adapter is not None:
        cfg.resume_from_adapter = args.resume_from_adapter
    if args.num_train_epochs is not None:
        cfg.num_train_epochs = args.num_train_epochs
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate

    os.makedirs(cfg.output_dir, exist_ok=True)

    print(f"[fine_tune] Loading model from: {cfg.model_path}")
    if cfg.resume_from_adapter:
        print(f"[fine_tune] Will resume LoRA training from: {cfg.resume_from_adapter}")
    model, tokenizer = load_model_and_tokenizer(cfg)

    print(f"[fine_tune] Loading training data from: {cfg.train_data_dir}")
    train_dataset = build_dataset(cfg.train_data_dir)

    if cfg.eval_data_dir:
        print(f"[fine_tune] Loading eval data from: {cfg.eval_data_dir}")
        eval_dataset = build_dataset(cfg.eval_data_dir)
    elif cfg.eval_split_ratio > 0:
        split = train_dataset.train_test_split(test_size=cfg.eval_split_ratio, seed=cfg.seed)
        train_dataset = split["train"]
        eval_dataset = split["test"]
    else:
        eval_dataset = None

    print(
        f"[fine_tune] Train rows: {len(train_dataset)} | "
        f"Eval rows: {len(eval_dataset) if eval_dataset is not None else 0}"
    )

    # Build the LoRA config; the trainer will wrap the model with it below.
    # Don't pre-wrap with `get_peft_model` here — newer TRL rejects passing
    # an already-wrapped PeftModel together with `peft_config=`.
    #
    # When resuming, the model is ALREADY a PeftModel (we attached the
    # existing adapter in load_model_and_tokenizer), so we must not pass a
    # fresh `peft_config` to SFTTrainer — that would either error out or
    # overwrite the loaded adapter with a freshly initialised one.
    lora_config = (
        None
        if cfg.resume_from_adapter
        else LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=cfg.lora_target_modules,
        )
    )

    training_args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        eval_steps=cfg.eval_steps if eval_dataset is not None else None,
        eval_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        bf16=cfg.bf16,
        fp16=cfg.fp16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        max_length=cfg.max_length,
        dataset_text_field="text",
        packing=False,
        seed=cfg.seed,
        report_to=cfg.report_to,
        save_total_limit=2,
        load_best_model_at_end=eval_dataset is not None,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,  # was `tokenizer=` in older TRL versions
        peft_config=lora_config,
    )

    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()

    print("[fine_tune] Starting training")
    trainer.train()

    adapter_dir = Path(cfg.output_dir) / "adapter"
    print(f"[fine_tune] Saving LoRA adapter -> {adapter_dir}")
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    if cfg.merge_and_save:
        merged_dir = Path(cfg.output_dir) / "merged"
        print(f"[fine_tune] Merging adapter into base weights -> {merged_dir}")
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))

    print("[fine_tune] Done")


if __name__ == "__main__":
    main()
