"""Fine-tuning LoRA de Qwen4 sur SQuAD (tâche RAG : passages + question -> réponse courte).

Principe : les 35 milliards de poids de Qwen4 restent gelés. À côté de quelques matrices W
choisies, on ajoute deux petites matrices A et B (rang r) : la couche calcule W·x + B·A·x et
seules A et B apprennent (quelques millions de paramètres). C'est LoRA.

Pourquoi pas QLoRA (modèle chargé en 4 bits) : dans Qwen4, les 256 experts de chaque couche
sont stockés en un seul tenseur 3D (mlp.experts.gate_up_proj), pas en couches linéaires.
bitsandbytes ne compresse que les couches linéaires : les experts (~90 % des poids)
resteraient en BF16 et le gain serait nul. On charge donc tout en BF16 sur plusieurs A100
(device_map="auto"), la table Engram (41 Go) restant en RAM CPU.

Où on greffe (les noms viennent de model.safetensors.index.json) :
- self_attn.{q,k,v,o}_proj : les 10 couches d'attention classique (1 couche sur 4) ;
- linear_attn.{in_proj_qkv,out_proj} : entrée et sortie des 30 couches d'attention linéaire.
Les experts, le routeur, l'Engram et la couche MTP restent gelés : le fine-tuning porte sur
« où regarder dans le contexte », pas sur les connaissances stockées dans les experts.

Données : split train de SQuAD, au format exact du pipeline (rag/prompt.py, mode « thinking »
désactivé), avec le bon passage mélangé à 2 passages au hasard (comme un top-3 FAISS).
La perte n'est calculée que sur la réponse : le modèle n'apprend pas à recopier le prompt.

Utilisation :
  python -m rag.finetune train --model <dossier HF> --out <dossier adaptateur>
  python -m rag.finetune merge --model <dossier HF> --adapter <dossier> --out <dossier fusionné>
"""
import argparse
import math
import random
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

from rag.prompt import build_messages

# Expression régulière évaluée par peft sur le nom complet de chaque module. Le préfixe
# (?!mtp\.) exclut la couche MTP (têtes de brouillon du décodage spéculatif).
TARGETS = (r"^(?!mtp\.).*layers\.\d+\."
           r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|out_proj))")


def build_examples(tok, n, k=3, seed=0):
    """Exemples tokenisés : input_ids et labels (-100 = token ignoré par la perte)."""
    train = load_dataset("rajpurkar/squad", split="train")
    contexts = sorted(set(train["context"]))
    rng = random.Random(seed)
    examples = []
    for i in rng.sample(range(len(train)), n):
        ex = train[i]
        passages = rng.sample(contexts, k - 1)
        passages.insert(rng.randrange(k), ex["context"])
        messages = build_messages(ex["question"], passages)
        # Même rendu que le serveur au moment de l'inférence (enable_thinking=False)
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        answer = ex["answers"]["text"][0] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        examples.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))
    return examples


def load_tokenizer(model_dir):
    # Le tokenizer principal de Qwen4 est du code maison (tiktoken) ; tokenizer-compat est
    # le même découpage au format standard de transformers (celui du test de charge).
    return AutoTokenizer.from_pretrained(f"{model_dir}/tokenizer-compat")


def train(args):
    tok = load_tokenizer(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto",
        max_memory={**{i: f"{args.gpu_mem}GiB" for i in range(torch.cuda.device_count())},
                    "cpu": "200GiB"})
    model.config.use_cache = False
    model.gradient_checkpointing_enable()  # recalcule les activations au lieu de les garder
    model.enable_input_require_grads()      # nécessaire avec le checkpointing et des poids gelés

    lora = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                      target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    examples = build_examples(tok, args.n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(examples) / args.accum)
    warmup = max(1, steps // 20)
    # Montée linéaire du learning rate sur 5 % des pas, puis descente linéaire jusqu'à 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / (steps - warmup))))

    device = model.get_input_embeddings().weight.device
    model.train()
    t0, running = time.time(), 0.0
    for i, (ids, labels) in enumerate(examples):
        ids = torch.tensor([ids[:args.max_len]], device=device)
        labels = torch.tensor([labels[:args.max_len]], device=device)
        # Un exemple à la fois (pas de padding) ; on accumule les gradients sur `accum`
        # exemples avant chaque mise à jour : batch effectif = accum.
        loss = model(input_ids=ids, labels=labels).loss / args.accum
        loss.backward()
        running += loss.item()
        if (i + 1) % args.accum == 0 or i + 1 == len(examples):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step = (i + 1) // args.accum
            if step % 10 == 0:
                print(f"pas {step}/{steps} | perte {running:.3f} | "
                      f"lr {sched.get_last_lr()[0]:.2e} | {time.time() - t0:.0f} s", flush=True)
            running = 0.0
    model.save_pretrained(args.out)  # n'enregistre que A et B (quelques dizaines de Mo)
    print(f"Adaptateur LoRA enregistré dans {args.out}")


def merge(args):
    """Ajoute B·A·(alpha/r) à chaque W ciblé et enregistre un modèle complet BF16, que le
    convertisseur GGUF de llama.cpp peut lire comme le modèle d'origine. Tout sur CPU."""
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                                                        device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out)
    print(f"Modèle fusionné enregistré dans {args.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "merge"])
    p.add_argument("--model", required=True, help="dossier du modèle HF d'origine")
    p.add_argument("--out", required=True)
    p.add_argument("--adapter", help="dossier de l'adaptateur (mode merge)")
    p.add_argument("--n", type=int, default=4000, help="exemples d'entraînement (1 époque)")
    p.add_argument("--r", type=int, default=16, help="rang LoRA (alpha = 2r)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--accum", type=int, default=16, help="batch effectif")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--gpu-mem", type=int, default=36, help="Gio de poids par GPU (A100 40 Go)")
    args = p.parse_args()
    train(args) if args.mode == "train" else merge(args)


if __name__ == "__main__":
    main()
