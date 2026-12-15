"""Baseline LLM generator with plain Hugging Face transformers (batch 1).

We do not use model.generate() because we want to time the two phases
separately (see the "Calcul ou mémoire ?" slide of the course):
  - prefill: the whole prompt in one forward pass, compute-bound  -> TTFT
  - decode:  one token per forward pass, memory-bandwidth-bound   -> TPOT
So we write the greedy loop ourselves, reusing the KV cache.
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFGenerator:
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="cuda")
        self.model.eval()

        # Instruct models can have several end-of-sequence tokens
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])

    def build_prompt(self, question, contexts):
        """Chat prompt with the retrieved passages numbered as context."""
        context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        messages = [
            {"role": "system",
             "content": "Answer the question using only the context. "
                        "Reply with a short answer, no explanation."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        return self.tok.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=32):
        input_ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")

        # GPU calls are asynchronous: synchronize before reading the clock,
        # otherwise we only measure the kernel launches.
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # --- Prefill: process the whole prompt, get the first token ---
        out = self.model(input_ids=input_ids, use_cache=True)
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        ttft = time.perf_counter() - t0

        # --- Decode: one token at a time, reusing the KV cache ---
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
            # first token is counted in TTFT, so TPOT is over the remaining ones
            "tpot_s": decode_time / max(len(tokens) - 1, 1),
            "decode_s": decode_time,
        }
