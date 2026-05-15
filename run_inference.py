"""Run text generation with the LoRA-fine-tuned Llama-3.2-1B-Instruct model.

Loads the base model and stacks the LoRA adapter saved by ``fine_tune.py``
on top, then either generates a continuation for a single prompt or drops
into an interactive REPL.

Examples
--------
    # Interactive prompt loop (default).
    python run_inference.py

    # One-shot prompt.
    python run_inference.py --prompt "Köln es en Stadt"

    # Use the standalone merged model directory instead of base + adapter.
    python run_inference.py --merged --prompt "Köln es en Stadt"

    # Compare against the base model with no adapter applied.
    python run_inference.py --no-adapter --prompt "Köln es en Stadt"

The training was raw-text continued pretraining (no chat template), so
prompts here are plain strings — give the model the start of an article
or a title and it'll continue.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

# --------------------------------------------------------------------------- #
# Defaults — kept in sync with fine_tune.py's output layout.                   #
# --------------------------------------------------------------------------- #

DEFAULT_BASE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent / "outputs" / "llama-3.2-1b-instruct-finetuned"
)
DEFAULT_ADAPTER_DIR = DEFAULT_OUTPUT_DIR / "adapter"
DEFAULT_MERGED_DIR = DEFAULT_OUTPUT_DIR / "merged"

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


# --------------------------------------------------------------------------- #
# Loading                                                                      #
# --------------------------------------------------------------------------- #


def load_model_and_tokenizer(
    base_model: str,
    adapter_path: Path | None,
    use_merged: bool,
    merged_path: Path,
    dtype: torch.dtype,
    device_map: str,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    if use_merged:
        if not merged_path.exists():
            raise FileNotFoundError(f"Merged model dir not found: {merged_path}")
        print(f"[infer] Loading merged model from: {merged_path}")
        tokenizer = AutoTokenizer.from_pretrained(merged_path, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            merged_path, dtype=dtype, device_map=device_map
        )
    else:
        print(f"[infer] Loading base model: {base_model}")
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=dtype, device_map=device_map
        )
        if adapter_path is not None:
            resolved = adapter_path.resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"Adapter dir not found: {resolved}")
            adapter_files = sorted(p.name for p in resolved.iterdir())
            print(f"[infer] Applying LoRA adapter from: {resolved}")
            print(f"[infer]   adapter dir contents: {adapter_files}")
            model = PeftModel.from_pretrained(model, str(resolved))
        else:
            print("[infer] No adapter being applied — running base model only.")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    # Sanity check: confirm the LoRA adapter is actually attached and active.
    if isinstance(model, PeftModel):
        try:
            active = model.active_adapters
            active = active() if callable(active) else active
        except Exception:
            active = "<unknown>"
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[infer]   PEFT wrapping confirmed. active_adapters={active} "
              f"trainable_params_in_loaded_state={trainable:,}")
    elif adapter_path is not None and not use_merged:
        print("[infer]   WARNING: model is not a PeftModel after load — "
              "the adapter was not applied.")

    return model, tokenizer


# --------------------------------------------------------------------------- #
# Generation                                                                   #
# --------------------------------------------------------------------------- #


def _input_device(model: AutoModelForCausalLM) -> torch.device:
    """Return a device suitable for putting input tensors on.

    Works for both single-device models and `device_map="auto"` placements.
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.no_grad()
def generate(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    seed: int | None,
    stream: bool = True,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)

    inputs = tokenizer(prompt, return_tensors="pt").to(_input_device(model))

    streamer = (
        TextStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            # Llama-3 uses a BPE tokenizer; the default cleanup pass is for
            # WordPiece and corrupts BPE output by stripping spaces before
            # punctuation. Forwarded to tokenizer.decode by TextStreamer.
            clean_up_tokenization_spaces=False,
        )
        if stream
        else None
    )

    do_sample = temperature > 0
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else 1.0,
        top_p=top_p if do_sample else 1.0,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )

    new_token_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(
        new_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to complete. Omit to drop into an interactive REPL.",
    )

    # --- Model source ------------------------------------------------------
    src = parser.add_argument_group("model source")
    src.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help=f"HF id or local path of the base model (default: {DEFAULT_BASE_MODEL}).",
    )
    src.add_argument(
        "--adapter-path",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
        help=f"LoRA adapter directory (default: {DEFAULT_ADAPTER_DIR}).",
    )
    src.add_argument(
        "--merged",
        action="store_true",
        help="Load the merged standalone model dir instead of base + adapter.",
    )
    src.add_argument(
        "--merged-path",
        type=Path,
        default=DEFAULT_MERGED_DIR,
        help=f"Merged model dir (default: {DEFAULT_MERGED_DIR}).",
    )
    src.add_argument(
        "--no-adapter",
        action="store_true",
        help="Run the base model only — useful to A/B against the fine-tune.",
    )

    # --- Generation params -------------------------------------------------
    gen = parser.add_argument_group("generation")
    gen.add_argument("--max-new-tokens", type=int, default=256)
    gen.add_argument("--temperature", type=float, default=0.7,
                     help="Set to 0 for greedy decoding.")
    gen.add_argument("--top-p", type=float, default=0.9)
    gen.add_argument("--repetition-penalty", type=float, default=1.1)
    gen.add_argument("--seed", type=int, default=None)
    gen.add_argument("--no-stream", action="store_true",
                     help="Don't stream tokens to stdout — print all at once.")

    # --- Hardware ----------------------------------------------------------
    hw = parser.add_argument_group("hardware")
    hw.add_argument("--dtype", choices=list(DTYPE_MAP), default="bfloat16")
    hw.add_argument("--device-map", type=str, default="auto",
                    help='"auto" (default), "cpu", "cuda", "mps", etc.')

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dtype = DTYPE_MAP[args.dtype]
    adapter_path = None if (args.no_adapter or args.merged) else args.adapter_path

    print(
        "[infer] mode flags: "
        f"no_adapter={args.no_adapter} merged={args.merged} "
        f"adapter_path_arg={args.adapter_path} -> effective_adapter_path={adapter_path}"
    )

    try:
        model, tokenizer = load_model_and_tokenizer(
            base_model=args.base_model,
            adapter_path=adapter_path,
            use_merged=args.merged,
            merged_path=args.merged_path,
            dtype=dtype,
            device_map=args.device_map,
        )
    except FileNotFoundError as exc:
        print(f"[infer] {exc}", file=sys.stderr)
        return 1

    stream = not args.no_stream
    print("[infer] Ready.\n")

    def run(prompt: str) -> None:
        # Echo the prompt first so streaming output reads as a single block.
        sys.stdout.write(prompt)
        sys.stdout.flush()
        completion = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            stream=stream,
        )
        if not stream:
            sys.stdout.write(completion)
        sys.stdout.write("\n")

    if args.prompt is not None:
        run(args.prompt)
        return 0

    print("Interactive mode — type a prompt and press Enter. Empty line or Ctrl-D exits.\n")
    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt.strip():
            break
        run(prompt)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
