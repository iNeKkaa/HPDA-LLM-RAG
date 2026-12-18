"""Quantification INT4 maison de Qwen3.5-35B-A3B depuis les poids BF16 (Phase 3).

Deux modes pour isoler l'apport de la calibration sur SQuAD (split train) :
  - gptq : GPTQ W4A16 (group_size=128, symétrique) calibré sur calib_squad.txt ;
  - rtn  : arrondi naïf W4A16 (Round-To-Nearest) sans aucune donnée de calibration.

Dans les deux cas, seuls les experts routés du MoE sont compressés en INT4 (même périmètre
que le preset officiel Qwen/Qwen3.5-35B-A3B-GPTQ-Int4) : l'attention, linear_attn,
shared_expert, le routeur, l'encodeur visuel, embed_tokens, lm_head et MTP restent en BF16.
Le modèle généré est au format compressed-tensors (pack-quantized), directement servi
par vLLM 0.19.1 avec les noyaux Marlin MoE.

Utilisation :
  python -m rag.quantize_qwen35 --mode gptq --out "$STORE/qwen35_maison/gptq-squad" \
      --calib "$STORE/qwen35_maison/calib_squad.txt" --num-samples 256
  python -m rag.quantize_qwen35 --mode rtn --out "$STORE/qwen35_maison/rtn-nocal"
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.utils import load_context
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from rag.prompt import SYSTEM

# Couches conservées en BF16 (aligné sur Qwen/Qwen3.5-35B-A3B-GPTQ-Int4).
IGNORE = [
    "lm_head",
    "re:.*embed_tokens.*",
    "re:.*visual.*",
    "re:.*attn.*",
    "re:.*shared_expert.*",
    r"re:.*mlp\.gate$",
    "re:.*mtp.*",
]


def load_calib_dataset(path: str, num_samples: int) -> Dataset:
    """Découpe le fichier généré par rag.calib en prompts RAG individuels."""
    raw = Path(path).read_text(encoding="utf-8")
    chunks = [c.strip() for c in raw.split(SYSTEM) if c.strip()]
    prompts = [f"{SYSTEM}\n\n{c}" for c in chunks[:num_samples]]
    if not prompts:
        raise ValueError(f"Aucun prompt trouvé dans {path}")
    print(f"Calibration : {len(prompts)} prompts chargés depuis {path}")
    return Dataset.from_dict({"text": prompts})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["gptq", "rtn"], required=True)
    p.add_argument("--calib", default=None, help="Fichier texte issu de rag.calib (requis pour gptq)")
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--max-seq-len", type=int, default=1024)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Chargement de {args.model} (BF16, offload CPU + linéarisation MoE)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with load_context(Qwen3_5MoeForConditionalGeneration):
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            local_files_only=True,
        )

    if args.mode == "gptq":
        if not args.calib:
            raise ValueError("--calib est requis en mode gptq")
        ds = load_calib_dataset(args.calib, args.num_samples)
        recipe = GPTQModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=IGNORE,
            dampening_frac=0.01,
        )
        oneshot(
            model=model,
            processor=tokenizer,
            dataset=ds,
            recipe=recipe,
            max_seq_length=args.max_seq_len,
            num_calibration_samples=len(ds),
            sequential_targets=["Qwen3_5MoeDecoderLayer"],
            output_dir=str(out_dir),
        )
    else:
        recipe = QuantizationModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=IGNORE,
        )
        oneshot(
            model=model,
            processor=tokenizer,
            recipe=recipe,
            output_dir=str(out_dir),
        )

    if not (out_dir / "tokenizer_config.json").exists():
        tokenizer.save_pretrained(str(out_dir))

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    print("quantization_config enregistré :")
    print(json.dumps(cfg.get("quantization_config"), indent=2))


if __name__ == "__main__":
    main()
