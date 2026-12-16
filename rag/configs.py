"""Phase 2 : compare les configs d'un modèle à sa référence et désigne les 3 configs retenues.

    python -m rag.configs results/configs_qwen4.jsonl  --ref llamacpp-qwen4-ref
    python -m rag.configs results/configs_qwen35.jsonl --ref <tag de la référence>

Règle de choix (la même pour les deux modèles, voir README « Phase 2 ») :
  pro-TTFT : TTFT perçu p50 le plus bas  (embedding + recherche + reranker + TTFT du LLM)
  pro-TPOT : TPOT p50 le plus bas
  mid      : bout en bout p50 le plus bas
parmi les configs dont le F1 est au plus 3 points sous celui de la référence.
Pour un tag mesuré plusieurs fois, garde la dernière mesure.
"""
import argparse
import json

MAX_F1_LOSS = 3.0  # garde-fou qualité, en points de F1


def perceived(r):
    return r["embed_p50_ms"] + r["search_p50_ms"] + r.get("rerank_p50_ms", 0) + r["ttft_p50_ms"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--ref", required=True, help="tag de la config de référence")
    args = p.parse_args()

    rows = {}
    for line in open(args.file, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[r["tag"]] = r
    ref = rows[args.ref]

    print(f"Référence {args.ref} : TTFT perçu {perceived(ref):.0f} ms, TPOT {ref['tpot_p50_ms']:.1f} ms, "
          f"bout en bout {ref['e2e_p50_ms']:.0f} ms, F1 {ref['f1']:.1f}\n")
    print("| Config | TTFT perçu p50 | TPOT p50 | Bout en bout p50 | F1 | Garde-fou F1 |")
    print("|---|---|---|---|---|---|")
    ok = []
    for tag, r in rows.items():
        good = r["f1"] >= ref["f1"] - MAX_F1_LOSS
        if good:
            ok.append(r)
        print(f"| {tag} | {perceived(r):.0f} ms ({perceived(r) - perceived(ref):+.0f}) "
              f"| {r['tpot_p50_ms']:.1f} ms ({r['tpot_p50_ms'] - ref['tpot_p50_ms']:+.1f}) "
              f"| {r['e2e_p50_ms']:.0f} ms ({r['e2e_p50_ms'] - ref['e2e_p50_ms']:+.0f}) "
              f"| {r['f1']:.1f} | {'ok' if good else 'NON'} |")

    print()
    for name, key in [("pro-TTFT", perceived), ("pro-TPOT", lambda r: r["tpot_p50_ms"]),
                      ("mid", lambda r: r["e2e_p50_ms"])]:
        best = min(ok, key=key)
        print(f"{name:9s} : {best['tag']}")


if __name__ == "__main__":
    main()
