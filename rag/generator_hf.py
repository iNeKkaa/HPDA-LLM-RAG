"""Baseline generator: plain Hugging Face transformers, batch 1.

Prefill and decode are timed separately with a manual greedy loop over the
KV cache, which gives exact TTFT (prefill + first token) and TPOT.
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

    def build_prompt(self, question, contexts):
        ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        messages = [
            {"role": "system", "content": "Answer the question using only the context. "
                                          "Reply with a short answer span, no explanation."},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"},
        ]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=32):
        ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model(input_ids=ids, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        ttft = time.perf_counter() - t0

        past, generated = out.past_key_values, [nxt]
        t1 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if nxt.item() == self.tok.eos_token_id:
                break
            out = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(nxt)
        torch.cuda.synchronize()
        decode = time.perf_counter() - t1
        n_new = len(generated)
        text = self.tok.decode(torch.cat(generated, dim=1)[0], skip_special_tokens=True)
        return {
            "text": text.strip(),
            "prompt_tokens": ids.shape[1],
            "new_tokens": n_new,
            "ttft_s": ttft,
            "tpot_s": decode / max(n_new - 1, 1),
        }
