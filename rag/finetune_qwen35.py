"""Fine-tuning LoRA de Qwen3.5-35B-A3B sur SQuAD (tâche RAG : passages + question -> réponse courte).

Adapté de rag/finetune.py (Qwen4) pour Qwen3.5-35B-A3B + vLLM :
  - Même protocole exact pour comparer Qwen4 et Qwen3.5 à armes égales :
    r = 16, alpha = 32, lr = 2e-4, batch effectif 16, 1 époque sur SQuAD train,
    perte calculée uniquement sur la réponse, mode thinking désactivé.
  - Greffes sur l'attention seulement (self_attn.{q,k,v,o}_proj et linear_attn.{in_proj_qkv,out_proj}),
    soit 100 matrices BF16 (les 30 720 matrices d'experts routés restent gelées).
  - Répartition sur 2 A100-40GB (model.visual ~0,83 Gio + couches 0-19 sur GPU 0,
    couches 20-39 + lm_head sur GPU 1 ; aucune clé 'cpu' globale).
  - Avantage propre à notre checkpoint INT4 maison (gptq-squad) : comme les 100 matrices
    d'attention y sont restées en BF16, on peut fusionner l'adaptateur LoRA directement
    dans gptq-squad sans avoir besoin de re-quantifier les experts.

Utilisation :
  python -m rag.finetune_qwen35 train --model <dossier BF16> --out <dossier adaptateur> --n 4000
  python -m rag.finetune_qwen35 merge --model "$STORE/qwen35_maison/gptq-squad" --adapter <adaptateur> --out <fusionné>
"""
import argparse
import json
import math
import os
import random
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from rag.prompt import build_messages

# 100 matrices d'attention (30 couches linear_attn × 2 + 10 couches self_attn × 4), hors MTP.
TARGETS = (
    r"^(?!mtp\.).*layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|out_proj))"
)


def build_examples(tok, n, k=3, seed=0):
    """Exemples SQuAD train au format exact du pipeline (perte sur la réponse seulement)."""
    train = load_dataset("rajpurkar/squad", split="train")
    contexts = sorted(set(train["context"]))
    rng = random.Random(seed)
    examples = []
    for i in rng.sample(range(len(train)), n):
        ex = train[i]
        passages = rng.sample(contexts, k - 1)
        passages.insert(rng.randrange(k), ex["context"])
        messages = build_messages(ex["question"], passages)
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        answer = ex["answers"]["text"][0] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        examples.append((p_ids + a_ids, len(a_ids)))
    return examples


def device_map_2gpu(model_dir):
    """Répartition explicite sur 2 A100 sans clé 'cpu' globale (évite l'erreur meta device d'accelerate).

    On lit les noms sur un squelette meta (comme dans rag/finetune.py, commit e4f465f) ;
    transformers 5.17 exige que chaque paramètre soit placé, donc model.visual (~0,83 Gio)
    va sur GPU 0 (évite tout offload CPU vers meta)."""
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with torch.device("meta"):
        skeleton = Qwen3_5MoeForConditionalGeneration(cfg)
    lm = skeleton.model.language_model
    n = len(lm.layers)
    dm = {"model.visual": 0, "lm_head": 1}
    for name, _ in lm.named_children():  # embed_tokens, norm, rotary_emb...
        if name != "layers":
            dm[f"model.language_model.{name}"] = 1 if name == "norm" else 0
    for i in range(n):
        dm[f"model.language_model.layers.{i}"] = int(i >= n // 2)
    return dm


def train(args):
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=device_map_2gpu(args.model),
        local_files_only=True,
    )
    on_gpu = sum(p.numel() for p in model.parameters() if p.device.type == "cuda")
    total = sum(p.numel() for p in model.parameters())
    print(f"Poids sur GPU : {on_gpu / 1e9:.1f} G sur {total / 1e9:.1f} G", flush=True)
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i} alloué : {torch.cuda.memory_allocated(i) / 2**30:.1f} Gio", flush=True)
    if on_gpu < 0.5 * total:
        raise SystemExit("Moins de la moitié des poids sur GPU : vérifier device_map_2gpu")

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.r,
        lora_alpha=2 * args.r,
        lora_dropout=0.05,
        target_modules=TARGETS,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    examples = build_examples(tok, args.n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(examples) / args.accum)
    warmup = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup)))
    )

    device = model.get_input_embeddings().weight.device
    model.train()
    t0, running = time.time(), 0.0
    log_every = 1 if steps < 10 else 10
    for i, (ids, n_ans) in enumerate(examples):
        ids_t = torch.tensor([ids[-args.max_len:]], device=device)
        logits = model(input_ids=ids_t, logits_to_keep=n_ans + 1).logits[0, :-1]
        target = ids_t[0, -n_ans:].to(logits.device)
        loss = torch.nn.functional.cross_entropy(logits.float(), target) / args.accum
        loss.backward()
        running += loss.item()
        if (i + 1) % args.accum == 0 or i + 1 == len(examples):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step = math.ceil((i + 1) / args.accum)
            if step == 1 or step % log_every == 0 or step == steps:
                print(
                    f"pas {step}/{steps} | perte {running:.3f} | "
                    f"lr {sched.get_last_lr()[0]:.2e} | {time.time() - t0:.0f} s",
                    flush=True,
                )
            running = 0.0

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    print(f"Adaptateur LoRA enregistré dans {args.out}")


def merge(args):
    """Fusion W' = W + (alpha/r)·B·A directement dans les tenseurs BF16 d'attention (y compris dans gptq-squad)."""
    cfg = json.load(open(f"{args.adapter}/adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = load_file(f"{args.adapter}/adapter_model.safetensors")

    deltas = {}
    for name in lora:
        if ".lora_A." in name:
            module = name.removeprefix("base_model.model.").split(".lora_A.")[0]
            a = lora[name].float()
            b = lora[name.replace(".lora_A.", ".lora_B.")].float()
            deltas[f"{module}.weight"] = scale * (b @ a)

    index = json.load(open(f"{args.model}/model.safetensors.index.json"))["weight_map"]
    missing = [k for k in deltas if k not in index]
    if missing:
        raise SystemExit(f"{len(missing)} matrices introuvables dans {args.model}, p. ex. {missing[:3]}")

    os.makedirs(args.out, exist_ok=True)
    touched = {index[k] for k in deltas}
    for entry in os.listdir(args.model):
        src, dst = f"{args.model}/{entry}", f"{args.out}/{entry}"
        if entry in touched:
            tensors = load_file(src)
            for k in tensors:
                if k in deltas:
                    tensors[k] = (tensors[k].float() + deltas[k]).to(tensors[k].dtype)
            save_file(tensors, dst, metadata={"format": "pt"})
        elif not os.path.exists(dst):
            os.symlink(os.path.realpath(src), dst)
    print(f"{len(deltas)} matrices fusionnées dans {len(touched)} fichiers -> {args.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "merge"])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--adapter")
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--max-len", type=int, default=1024)
    args = p.parse_args()
    train(args) if args.mode == "train" else merge(args)


if __name__ == "__main__":
    main()
