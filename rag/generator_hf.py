"""Générateur LLM de référence avec Hugging Face transformers seul (batch 1).

On n'utilise pas model.generate() car on veut chronométrer les deux phases
séparément (voir la diapo « Calcul ou mémoire ? » du cours) :
  - prefill : tout le prompt en une passe avant, limité par le calcul         -> TTFT
  - decode :  un token par passe avant, limité par la bande passante mémoire  -> TPOT
On écrit donc nous-mêmes la boucle gloutonne, en réutilisant le KV cache.
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.prompt import build_messages


class HFGenerator:
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="cuda")
        self.model.eval()

        # Les modèles Instruct peuvent avoir plusieurs tokens de fin de séquence
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])

    def build_prompt(self, question, contexts):
        """Applique le chat template du modèle au prompt commun."""
        return self.tok.apply_chat_template(
            build_messages(question, contexts), tokenize=False,
            add_generation_prompt=True, enable_thinking=False)  # ignoré par Qwen2.5

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=32):
        input_ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")

        # Les appels GPU sont asynchrones : synchroniser avant de lire l'horloge,
        # sinon on ne mesure que les lancements de kernels.
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # --- Prefill : traite tout le prompt, obtient le premier token ---
        out = self.model(input_ids=input_ids, use_cache=True)
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        ttft = time.perf_counter() - t0

        # --- Decode : un token à la fois, en réutilisant le KV cache ---
        tokens = [next_token]
        t1 = time.perf_counter()
        while len(tokens) < max_new_tokens and next_token.item() not in self.eos_ids:
            out = self.model(input_ids=next_token,
                             past_key_values=out.past_key_values, use_cache=True)
            next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens.append(next_token)
        torch.cuda.synchronize()
        decode_time = time.perf_counter() - t1

        text = self.tok.decode(torch.cat(tokens, dim=1)[0], skip_special_tokens=True)
        return {
            "text": text.strip(),
            "prompt_tokens": input_ids.shape[1],
            "new_tokens": len(tokens),
            "ttft_s": ttft,
            # le premier token est compté dans le TTFT, donc le TPOT porte sur les suivants
            "tpot_s": decode_time / max(len(tokens) - 1, 1),
            "decode_s": decode_time,
        }
