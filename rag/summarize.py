"""Affiche un résumé des résultats bruts (pipeline à 1 utilisateur + tests de charge).

    python -m rag.summarize

Tests de charge : médiane sur les exécutions répétées de chaque niveau de concurrence
(fichiers results/bench/<tag>_c<users>_r<run>.json écrits par `vllm bench serve`).
"""
import glob
import json
import os
import re
import statistics
from collections import defaultdict


def pipeline_rows(pattern="results/pipeline*.jsonl"):
    # Un fichier par lot d'expériences (pipeline.jsonl, pipeline_topk_prefix.jsonl...) :
    # chacun écrit dans le sien, pas de conflit Git.
    rows = [json.loads(line) for f in sorted(glob.glob(pattern)) for line in open(f) if line.strip()]
    for r in rows:
        print("%-20s TTFT %6.1f ms  TPOT %5.2f ms  e2e p50/p95 %4.0f/%4.0f ms  EM/F1 %4.1f/%4.1f  embed %4.1f ms"
              % (r["tag"], r["ttft_p50_ms"], r["tpot_p50_ms"], r["e2e_p50_ms"], r["e2e_p95_ms"],
                 r["em"], r["f1"], r["embed_p50_ms"]))


def bench_rows(pattern="results/bench/*_c*_r*.json"):
    # runs[tag][users] = liste de dicts de résultats (un par répétition)
    runs = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(pattern):
        m = re.match(r"(.+)_c(\d+)_r\d+\.json", os.path.basename(f))
        runs[m.group(1)][int(m.group(2))].append(json.load(open(f)))
    for tag in sorted(runs):
        for users in sorted(runs[tag]):
            rs = runs[tag][users]
            med = lambda k: statistics.median(r[k] for r in rs)
            failed = sum(r.get("failed", 0) for r in rs)
            print("%-20s %2d users  %4.0f tok/s  TTFT p50 %5.0f p99 %5.0f ms  TPOT p50 %5.1f ms  (%d runs%s)"
                  % (tag, users, med("output_throughput"), med("median_ttft_ms"), med("p99_ttft_ms"),
                     med("median_tpot_ms"), len(rs), ", %d failed requests" % failed if failed else ""))


if __name__ == "__main__":
    pipeline_rows()
    print()
    bench_rows()
