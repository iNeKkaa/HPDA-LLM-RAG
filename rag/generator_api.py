"""Générateur qui interroge un serveur compatible OpenAI (vLLM, SGLang,
serveur llama.cpp...). Le même client est utilisé pour tous les moteurs, donc
la comparaison entre moteurs est équitable.

La latence est mesurée côté client, en streaming :
  TTFT = temps jusqu'à l'arrivée du premier fragment de texte généré
  TPOT = temps de génération restant / (tokens générés - 1)
Elle inclut donc le surcoût HTTP (faible, en local).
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
            temperature=0.0,  # décodage glouton, réponses reproductibles
            stream=True,
            stream_options={"include_usage": True},  # nombres de tokens dans le dernier fragment
            # le mode « thinking » de Qwen3.x ajouterait des centaines de tokens cachés : on le désactive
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

        first = first or end  # réponse vide : aucun fragment avec du texte
        n_new = usage.completion_tokens if usage else 1
        return {
            "text": text.strip(),
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "new_tokens": n_new,
            "ttft_s": first - t0,
            "tpot_s": (end - first) / max(n_new - 1, 1),
            "decode_s": end - first,
        }
