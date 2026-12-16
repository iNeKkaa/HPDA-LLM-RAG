"""Décompose le TTFT d'une requête à partir d'une trace Nsight Systems (slurm/nsys_vllm.slurm).

    python -m rag.gpu_gaps trace.sqlite --client client.txt --tag vllm-moe-int4

Les requêtes de prefill sont espacées d'une seconde : sur la frise, les noyaux d'une
requête forment un « paquet » séparé des autres par un long silence. Pour chaque paquet :
  calcul GPU       = durée pendant laquelle au moins un noyau tourne
  GPU en attente   = trous entre les noyaux, à l'intérieur du paquet (le GPU attend le CPU)
  hors GPU         = TTFT mesuré par le client - durée du paquet (HTTP, tokenisation,
                     ordonnancement avant le premier noyau et après le dernier)
Ajoute la médiane à results/profiling/nsys_gaps.jsonl.
"""
import argparse
import json
import os
import re
import sqlite3
import statistics


def bursts(intervals, gap_ns=300e6):
    """Regroupe des intervalles (début, fin) triés en paquets séparés de plus de gap_ns."""
    groups, current = [], [intervals[0]]
    last_end = intervals[0][1]
    for start, end in intervals[1:]:
        if start - last_end > gap_ns:
            groups.append(current)
            current = []
        current.append((start, end))
        last_end = max(last_end, end)
    groups.append(current)
    return groups


def busy_ns(group):
    """Durée de l'union des intervalles (plusieurs noyaux peuvent se chevaucher)."""
    total, cur_start, cur_end = 0, None, None
    for start, end in sorted(group):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    return total + (cur_end - cur_start)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sqlite")
    p.add_argument("--client", required=True, help="sortie de rag.profile_requests (durées client)")
    p.add_argument("--tag", required=True)
    p.add_argument("--out", default="results/profiling/nsys_gaps.jsonl")
    args = p.parse_args()

    db = sqlite3.connect(args.sqlite)
    kernels = db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    groups = bursts(kernels)
    client_ms = [float(m) for m in re.findall(r"durée client ([0-9.]+) ms", open(args.client, encoding="utf-8").read())]
    if len(groups) != len(client_ms):
        print(f"ATTENTION : {len(groups)} paquets de noyaux pour {len(client_ms)} requêtes")
    n = min(len(groups), len(client_ms))

    rows = []
    for g, ttft in zip(groups[-n:], client_ms[-n:]):
        span = (max(e for _, e in g) - g[0][0]) / 1e6
        busy = busy_ns(g) / 1e6
        rows.append({"ttft_ms": ttft, "gpu_busy_ms": busy, "gpu_idle_in_request_ms": span - busy,
                     "outside_gpu_ms": ttft - span, "kernels": len(g)})
    med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    print(f"{args.tag} : médiane sur {n} requêtes de prefill")
    for k, v in med.items():
        print(f"  {k:24s} {v:8.1f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps({"tag": args.tag, "n": n, "median": med, "requests": rows}) + "\n")


if __name__ == "__main__":
    main()
