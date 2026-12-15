"""Generator that talks to an OpenAI-compatible server (vLLM, SGLang,
llama.cpp server...). The same client is used for every engine, so the
comparison between engines is fair.

Latency is measured on the client side with streaming:
  TTFT = time until the first generated text chunk arrives
  TPOT = remaining generation time / (generated tokens - 1)
It therefore includes the (small, local) HTTP overhead.
"""
import time

from openai import OpenAI


class APIGenerator:
    def __init__(self, model, base_url="http://localhost:8000/v1"):
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key="none")

    def generate(self, messages, max_new_tokens=32):
        t0 = time.perf_counter()
        first = None
        text = ""
        usage = None

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=0.0,  # greedy decoding, reproducible answers
            stream=True,
            stream_options={"include_usage": True},  # token counts in the last chunk
            # Qwen3.x "thinking" mode would add hundreds of hidden tokens: disable it
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if first is None:
                    first = time.perf_counter()
                text += chunk.choices[0].delta.content
            if chunk.usage:
                usage = chunk.usage
        end = time.perf_counter()

        first = first or end  # empty answer: no chunk with text
        n_new = usage.completion_tokens if usage else 1
        return {
            "text": text.strip(),
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "new_tokens": n_new,
            "ttft_s": first - t0,
            "tpot_s": (end - first) / max(n_new - 1, 1),
            "decode_s": end - first,
        }
