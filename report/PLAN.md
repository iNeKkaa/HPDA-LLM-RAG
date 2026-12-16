# Plan du rapport (rendu le 20 décembre 2026)

Fil conducteur : **répondre vite au premier utilisateur** (TTFT) sans perdre en qualité,
puis tenir la charge. Chaque partie répond à une question, avec la mesure qui tranche.
Sources : [docs/JOURNAL.md](../docs/JOURNAL.md) (chiffres), [docs/FICHE.md](../docs/FICHE.md)
(explications), figures du lot B6 (`docs/figures/`).

## 1. Introduction (1 page)
- Le besoin : assistant questions-réponses interactif. TTFT p95 < 1 s, TPOT p95 < 50 ms,
  1 à 64 utilisateurs, qualité égale ou meilleure.
- La demande du prof : priorité au TTFT. Recall@k comme métrique de la recherche.
- Annonce du plan.

## 2. Le système mesuré et la méthode (2-3 pages)
- Le pipeline : embedding, FAISS, (reranker), prompt, prefill, decode. Schéma du trajet.
- Les données : SQuAD v1.1, 2 067 passages, 195 questions mesurées. Pourquoi SQuAD.
- Les métriques : TTFT, TTFT perçu, TPOT, débit, p50 / p95, Recall@k, EM, F1.
- La méthode : échauffement, graine fixe, mêmes questions partout, 3 runs par palier sous
  charge, un job SLURM par expérience, résultats bruts versionnés.
- L'environnement : FT3, A100 40 Go, CUDA 12.8 (donc vLLM 0.19.1, SGLang 0.5.10), 32 CPU
  par GPU.

## 3. Comprendre le GPU : prefill et decode (2 pages)
- Prefill compute-bound, decode memory-bound. Le KV cache.
- La roofline (figure) : 7B prefill à 43 % du pic, decode à 1,13 To/s sur 1,55.
- Conséquence : le TTFT dépend de la longueur du prompt, le TPOT des octets de poids lus.

## 4. Choisir le modèle et le moteur (3-4 pages)
- Baseline 7B dans transformers, puis le même dans vLLM : l'effet du moteur seul.
- Le MoE Qwen3.5-35B-A3B : TPOT ÷ 1,8 et +4 points de F1, mais prefill 2× plus lent.
  Explication : grille des experts, 12,6 % du pic, ~40 ms hors GPU (limite : Nsight).
- Denses de même génération (9B, 27B) : le gain vient de l'architecture.
- Quantification : INT4, INT8, FP8 ; Ampere sans FP8 natif ; effet sur le TPOT et sous charge.
- Moteurs : vLLM, SGLang, llama.cpp ; montée en charge de 1 à 64 (figure) ; les politiques
  d'ordonnancement.
- Qwen4 : la table Engram, disque contre RAM.

## 5. Raccourcir le chemin du premier mot (3-4 pages) — le cœur de la demande du prof
- Synthèse du TTFT perçu par variante (figure en barres empilées).
- Le nombre de passages k : Recall@k, TTFT, F1 (lot B1).
- Le reranker : envoyer moins de contexte mais plus pertinent. bge (échec), MiniLM, Qwen3
  0.6B / 4B : qualité contre coût ; pipeline avec 1 passage (lot B3).
- L'embedding : taille du modèle contre ms ajoutées (lot B4) ; partage du GPU avec vLLM.
- Le cache de préfixe : 1 à 4 ms ; pourquoi si peu dans un RAG.
- Le speculative decoding : TPOT en baisse mais TTFT en hausse.
- La recherche vectorielle : CPU suffit à 2 000 vecteurs ; GPU utile à 1 million.

## 6. Autre architecture GPU : T4 contre A100 (1 page)
- Bande passante 5× plus faible, TPOT 4× plus lent, même qualité.

## 7. Recommandation et limites (1-2 pages)
- Config recommandée pour le TTFT, et pour la qualité / fluidité ; les deux sous 1 s.
- Limites : un seul jeu de données et petit corpus ; Nsight non abouti ; énergie non
  mesurée ; cuVS impossible (Python 3.12 requis) ; versions bloquées par CUDA 12.8.

## Annexes
- Comment reproduire (commandes SLURM, `python -m rag.summarize`).
- Tableaux complets.

## Répartition proposée
| Partie | Qui | Dépend de |
|---|---|---|
| 1, 2, 3 | Antoine | rien, à écrire dès maintenant |
| 4 | Antoine | rien |
| 5 | Antoine + collègue | lots B3, B4 (résultats) |
| 6 | Antoine | rien |
| 7 | ensemble | tout |
| Figures | collègue | lot B6 |
