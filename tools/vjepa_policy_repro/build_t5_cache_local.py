"""Local T5-XXL text-embedding cache builder for the V-JEPA-Policy pipeline.

Why this exists (log entry 二十四, 2026-11-30 resource change): the official
`python -m vjepa_policy.text_embeddings` loads T5EncoderModel in fp32
(~19 GB RAM for the 4.75B-param encoder). The local WSL box has 15 GB RAM, so
this variant loads the encoder in bf16 onto the RTX 4070 (9.5 GB VRAM), encodes
with the SAME payload/hash/filename/atomic-write scheme as upstream
`encode_prompts`, and stores `context` cast back to float32 so the cache files
are dtype-identical to official ones. Numerical caveat: bf16 encode differs
from official fp32 at ~1e-3 relative magnitude (recorded in the log; rebuild
with the official CLI on a larger machine if exact parity is ever needed).

Prompt set: reuses upstream `read_prompts` verbatim — no divergence possible.

Usage (WSL, after rlDS->LeRobot conversion and T5 download):
  python build_t5_cache_local.py \
      --dataset-dir data/libero_lerobot/libero_object_no_noops_1.0.0_lerobot \
      --dataset-dir data/libero_lerobot/libero_goal_no_noops_1.0.0_lerobot \
      --dataset-dir data/libero_lerobot/libero_spatial_no_noops_1.0.0_lerobot \
      --dataset-dir data/libero_lerobot/libero_10_no_noops_1.0.0_lerobot \
      --cache-dir cache/libero_t5 \
      --model-path weights/t5-v1_1-xxl
"""
import argparse
import hashlib

import torch
from tqdm import tqdm

from vjepa_policy.text_embeddings import read_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", action="append", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--model-path", required=True,
                        help="local snapshot dir of google/t5-v1_1-xxl")
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from pathlib import Path
    from transformers import AutoTokenizer, T5EncoderModel

    prompts = read_prompts(args.dataset_dir, "task")
    print(f"{len(prompts)} unique prompts")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    encoder = T5EncoderModel.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16
    ).to(args.device).eval()

    d_model = encoder.config.d_model
    for prompt in tqdm(prompts, desc="Encoding task prompts (bf16->fp32)"):
        unpadded = tokenizer(prompt, padding=False, truncation=False,
                             return_tensors="pt")
        prompt_length = unpadded.input_ids.shape[1]
        if prompt_length > args.context_length:
            raise ValueError(
                f"Prompt needs {prompt_length} tokens > context_length="
                f"{args.context_length}: {prompt!r}"
            )
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        output_path = cache_dir / f"{digest}.t5_len{args.context_length}.pt"
        if output_path.is_file():
            continue
        tokens = tokenizer(prompt, max_length=args.context_length,
                           padding="max_length", truncation=False,
                           return_tensors="pt")
        with torch.no_grad():
            context = encoder(
                input_ids=tokens.input_ids.to(args.device),
                attention_mask=tokens.attention_mask.to(args.device),
            ).last_hidden_state[0].float().cpu()  # bf16 encode -> fp32 store
        assert context.shape == (args.context_length, d_model)
        assert torch.isfinite(context).all()
        temporary = output_path.with_suffix(".tmp")
        torch.save({"context": context, "mask": tokens.attention_mask[0].bool()},
                   temporary)
        temporary.replace(output_path)

    # Re-validate every entry with the same checks as upstream encode_prompts.
    for prompt in prompts:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        path = cache_dir / f"{digest}.t5_len{args.context_length}.pt"
        cached = torch.load(path, map_location="cpu", weights_only=True)
        assert cached["context"].shape == (args.context_length, d_model)
        assert cached["context"].dtype == torch.float32
        assert torch.isfinite(cached["context"]).all()
        assert cached["mask"].shape == (args.context_length,)
    print(f"CACHE_OK {len(prompts)} entries in {cache_dir}")


if __name__ == "__main__":
    main()
