# HPDA 2026 – LLM + RAG : optimisation GPU d'un système RAG complet

Projet PAH « Déploiement IA HPML » – CY Tech ING3, 2026–2027.

Auteurs : Antoine Metz (@iNeKkaa), Nathan Poireault (@poireaultn), Thierry Berard (@ThryB64)

Pour comprendre le projet rapidement :
- [AGENTS.md](AGENTS.md) : contexte, organisation, exécution sur FT3 (aussi pour les assistants IA) ;
- [docs/CODE.md](docs/CODE.md) : le code, les leviers d'optimisation testés, les corrections ;
- [docs/JOURNAL.md](docs/JOURNAL.md) : journal chronologique, résultats et problèmes rencontrés.

## Objectif

Étudier et optimiser la partie GPU d'un système de génération augmentée par recherche
(embedding → recherche vectorielle → génération par le LLM), et non construire une
application.

## Scénario visé

Assistant de questions-réponses sur documents, interactif, plusieurs utilisateurs
simultanés.

| Métrique | Pourquoi | Cible |
|---|---|---|
| TTFT p95 | réactivité perçue, limitée par le prefill (calcul) | < 1 s |
| TPOT p95 | vitesse de lecture, limitée par le décodage (bande passante) | < 50 ms |
| Latence de bout en bout p50/p95/p99 | requête complète, recherche comprise | – |
| Débit (tokens/s) selon le nombre d'utilisateurs | capacité de service | 1 à 64 utilisateurs |
| Mémoire GPU (poids, cache KV, index) | tout partage le même GPU | ≤ 40 Go (A100) |
| Recall@k, MRR | la qualité de la recherche ne doit pas baisser | – |
| EM / F1 | la qualité des réponses ne doit pas baisser | – |

## Jeu d'évaluation

SQuAD v1.1 : les paragraphes uniques de la validation forment le corpus ; chaque question
fournit le bon paragraphe (vérité terrain de la recherche) et les bonnes réponses (EM/F1).
Même jeu, graine fixe, pour toutes les variantes.

## Expériences

| Étape | Variantes | État |
|---|---|---|
| Embedding | bge-small, bge-base, bge-large ; A100 et T4 | fait |
| Recherche vectorielle | FAISS CPU / GPU, Flat / IVF-PQ, de 2k à 1M vecteurs, entraînement GPU | fait (cuVS impossible : Python ≥ 3.12 requis) |
| LLM principal | Qwen3.5-35B-A3B (MoE, ~3B actifs) : GPTQ-Int4 sur 1 A100, FP8 sur 2 A100 | fait |
| LLM de référence | Qwen3.5-9B BF16, Qwen3.5-27B GPTQ-Int4 ; Qwen2.5-7B pour l'effet du moteur | fait |
| Moteur de service | transformers (baseline), vLLM, SGLang, llama.cpp (sur A100) | fait |
| Quantification | BF16, FP8, INT8 (Q8_0), INT4 (GPTQ, Q4_K_M) | fait |
| Matériel | A100-PCIE-40GB contre T4 (Turing) : embeddings et llama.cpp | fait : décodage 4× plus lent sur T4 (bande passante) |
| Top-k et cache de préfixe | k = 1, 3, 5, 10, cache de préfixe vLLM activé / désactivé | fait (session B) : k = 3 meilleur compromis TTFT ; cache de préfixe non mesurable sur le MoE hybride |
| **Qwen4-35B-A3B** (demande du prof) | GGUF INT4 dans llama.cpp ; table Engram (n-grammes, ~20B paramètres) lue sur disque à la demande ou chargée en RAM CPU | fait (Antoine) : en RAM, TTFT 242 ms contre 899 sur disque |
| Profilage | profileur PyTorch de vLLM, roofline (`python -m rag.roofline`) | fait (Antoine) : prefill du MoE à 13 % du pic |
| Reranker | N candidats reclassés, top 3 ou top 1 gardés ; bge, MiniLM, Qwen3 0.6B/4B | test sur le top-20 : MiniLM Recall@1 0,85 en 16 ms (rentable), Qwen3 aussi précis mais 124-495 ms ; **pipeline complet à lancer (session B)** |
| Speculative decoding | tête MTP de Qwen3.5, 1 ou 3 tokens proposés d'avance | fait (session B) : décodage −35 % sur du vrai RAG, TTFT +10 ms |

Résultats détaillés et interprétation : [docs/JOURNAL.md](docs/JOURNAL.md).

## Priorité donnée par le prof : le TTFT

Le prof veut un système qui **répond vite au premier utilisateur** : la métrique principale
est le **TTFT** (temps avant le premier token), puis le TPOT. Le RAG pèse sur le TTFT de deux
façons : un coût fixe avant le LLM (embedding + recherche, ~10–15 ms, que l'accélération du
LLM ne réduit pas : loi d'Amdahl) et un prompt rallongé (~20 → ~560 tokens) que le prefill
doit traiter. Il veut aussi Recall@k comme métrique de la recherche, et **Qwen4** dans les
résultats, avec une explication de son poids dans le rapport.

### Synthèse : ce que voit l'utilisateur avant le premier mot

`python -m rag.ttft_table` (détail et analyse dans [docs/JOURNAL.md](docs/JOURNAL.md)).
TTFT perçu = embedding + recherche + reranker + TTFT du LLM ; A100, 1 utilisateur.

| Variante | TTFT perçu p50 | dont RAG | Bout en bout p50 | Speedup | F1 |
|---|---|---|---|---|---|
| Baseline : Qwen2.5-7B, transformers | **62 ms** | 9 ms | 143 ms | 1,00× | 74,5 |
| Même 7B, vLLM | 68 ms | 17 ms | 118 ms | 1,21× | 73,9 |
| Même 7B, vLLM, 5 passages (k = 5) | 90 ms | 17 ms | 144 ms | 1,00× | 77,4 |
| MoE 35B-A3B INT4, vLLM (k = 3) | 112 ms | 14 ms | 133 ms | 1,07× | **78,5** |
| MoE, 1 seul passage (k = 1) | 69 ms | 14 ms | **102 ms** | **1,40×** | 68,2 |
| MoE + speculative decoding MTP | 123 ms | 14 ms | 149 ms | 0,96× | 78,3 |
| MoE, llama.cpp | 215 ms | 10 ms | 257 ms | 0,56× | 78,8 |
| Qwen4, llama.cpp, table en RAM | 252 ms | 10 ms | 333 ms | 0,43× | 68,2 |

- **La baseline a déjà le meilleur premier token** : le prefill est limité par le calcul,
  transformers fait déjà de bons GEMM. vLLM accélère le décodage (22,2 → 12,6 ms par
  token), pas le premier token (54 → 51 ms).
- **Speedup de bout en bout plafonné à 1,2–1,4×** : réponses courtes (~13 tokens), donc le
  TTFT pèse lourd, et le coût fixe du RAG (9 à 17 ms) ne bouge pas (loi d'Amdahl).
- **Seul levier qui réduit nettement le TTFT : moins de passages** (k = 1), au prix de
  10 points de F1. Le MoE achète +4 points de F1 avec ~45 ms de TTFT en plus.
- Speculative decoding, reranker et 2 GPU allongent le TTFT : ils servent la génération,
  la qualité ou la mémoire, pas le premier mot.
- L'embedding ralentit quand il partage le GPU avec vLLM (13 à 19 ms contre ~9 ms).
- Cache de préfixe (mesuré sur le 7B) : 1 à 4 ms de gain seulement, car dans un RAG seule la
  consigne système est commune aux questions. Le 7B avec 5 passages approche la qualité du
  MoE (F1 77,4 contre 78,5) avec un premier token plus rapide (90 contre 112 ms perçus).

## Répartition du travail (pour ne pas se marcher dessus)

Deux sessions travaillent en parallèle, chacune sur **son propre compte FT3** :
- **session A** : Antoine (ici) ;
- **session B** : collègue, avec sa session CESGA et Gemini.

Chaque lot écrit dans **ses propres fichiers de résultats** : aucun conflit Git possible.
Avant de commencer et avant de pousser : `git pull --rebase`. Ne jamais lancer un lot
attribué à l'autre session.

| Lot | Session | Commande | Écrit uniquement dans | État |
|---|---|---|---|---|
| llama.cpp sur T4 | A | `slurm/llamacpp.slurm` | `results/bench/llamacpp-*-t4_*`, `results/pipeline.jsonl` | fait |
| Qwen4 (Engram sur disque / en RAM CPU) | A | `slurm/llamacpp.slurm` | `results/pipeline.jsonl`, `results/bench/llamacpp-qwen4-*` | fait |
| Profilage / roofline | A | `slurm/profile_vllm.slurm` | `results/profiling/` | fait |
| Nsight Systems : où partent les ~40 ms hors GPU du MoE | A | `slurm/nsys_vllm.slurm` | `results/profiling/nsys_gaps.jsonl` | abandonné : vLLM se fige sous nsys (2 essais) ; limite dans le rapport |
| Test reranker Qwen3 (0.6B, 4B) contre MiniLM sur le top-20 FAISS | A | job de test | `docs/JOURNAL.md`, `logs/rerank_test_qwen_*` | fait |
| Cache de préfixe sur Qwen2.5-7B (repris du lot B1) | A | `slurm/topk_prefix.slurm` (`MODEL`, `TAG=vllm-7b-bf16`) | `results/pipeline_topk_prefix.jsonl` (tags `vllm-7b-bf16-k*`) | fait : 1 à 4 ms de gain |
| Synthèse TTFT | A | `python -m rag.ttft_table` | `docs/JOURNAL.md`, `README.md` | fait |
| Journal, diapos, documentation, synthèse du rapport | A | – | `docs/`, `README.md` | continu |
| **B1. Top-k + cache de préfixe** | **B** | `./slurm/run_topk_prefix.sh` | `results/pipeline_topk_prefix.jsonl`, `results/answers/vllm-moe-int4-k*`, `logs/topk_*` | fait |
| **B2. Speculative decoding (MTP)** | **B** | `./slurm/run_spec_decoding.sh` | `results/pipeline_spec.jsonl`, `results/bench/vllm-moe-int4-mtp*`, `results/answers/vllm-moe-int4-mtp*`, `logs/vllm_*` de ces jobs | fait |
| **B3. Reranker** | **B** | `./slurm/run_rerank.sh` (3 lancements, voir plus bas) | `results/pipeline_rerank.jsonl`, `results/answers/vllm-moe-int4-rerank*`, `logs/rerank_*` | **à relancer** |
| **B4. Embedding plus gros dans le pipeline** | **B** | `./slurm/run_embed_pipeline.sh` | `results/pipeline_embed.jsonl`, `results/answers/vllm-moe-int4-embed-*`, `logs/vllm_*` de ces jobs | **à lancer** |
| **B5. Quantification du 7B dans vLLM** | **B** | `./slurm/run_quant7b.sh` | `results/pipeline_quant7b.jsonl`, `results/bench/vllm-7b-int*`, `results/answers/vllm-7b-int*`, `logs/vllm_*` de ces jobs | **à lancer** |
| **B6. Figures du rapport par script** | **B** | `python -m rag.figures` (à écrire) | `rag/figures.py`, `docs/figures/` | **à faire** |

Les lots B sont indépendants : les lancer tous d'un coup, ils attendront leur tour dans
la file. Quand un lot est fini et poussé, la session A
l'intègre au journal et aux diapos.

Ce que chaque lot apporte (priorité TTFT du prof) :
- **B1** : nombre de passages (k) contre qualité et TTFT ; gain du cache de préfixe sur le TTFT.
- **B2** : le modèle propose 1 ou 3 tokens d'avance et les vérifie en une passe : TPOT plus
  bas pour un utilisateur ? Et que devient le débit sous charge ?
- **B3** : reclasser 10 à 50 candidats avant le LLM : combien de qualité gagnée pour combien
  de millisecondes ajoutées avant le premier token ? 1er run avec bge-reranker-base :
  il dégrade la recherche (voir le journal). Test rapide fait en session A : MiniLM et
  Qwen3 placent le bon passage 1er dans 85 % des cas (FAISS seul : 71 %). Question à
  trancher dans le pipeline : **reclasser 20 candidats et n'envoyer qu'un passage** fait-il
  gagner du TTFT perçu sans perdre de F1 ? `git pull` d'abord, puis 3 lancements :
  ```bash
  ./slurm/run_rerank.sh                                                         # MiniLM, top 3, N = 10 20 50
  NS=20 TOPK=1 ./slurm/run_rerank.sh                                            # MiniLM, top 1
  RERANKER=Qwen/Qwen3-Reranker-0.6B SUFFIX=-qwen3 NS=20 TOPK=1 ./slurm/run_rerank.sh   # Qwen3, top 1
  ```
  Tags attendus : `vllm-moe-int4-rerank{10,20,50}-minilm`, `vllm-moe-int4-rerank20-minilm-k1`,
  `vllm-moe-int4-rerank20-qwen3-k1`. À comparer avec `vllm-moe-int4-k1-prefix-off` et
  `vllm-moe-int4` (lot B1).
- **B4** : bge-base et bge-large au lieu de bge-small. Le modèle d'embedding est sur le
  chemin du premier token : le Recall@3 et le F1 gagnés valent-ils les ms ajoutées ?
  Référence déjà mesurée : tag `vllm-moe-int4` (bge-small).
- **B5 (prioritaire)** : Qwen2.5-7B en INT8 (GPTQ) et INT4 (AWQ) dans vLLM, comparé au BF16 (tag
  `vllm-7b-bf16`). Hypothèse : TPOT plus bas (moins d'octets lus), TTFT inchangé (prefill
  limité par le calcul). Qualité : perte d'EM / F1 ? **Pourquoi prioritaire** : on compare
  aujourd'hui un 7B BF16 à un MoE INT4 ; le 7B INT4 dit quelle part de l'avance du MoE en TPOT
  vient de l'architecture et quelle part de la quantification.
- **B6** : écrire `rag/figures.py` (matplotlib, court et commenté, en français) qui lit
  `results/` et produit dans `docs/figures/` des PNG pour le rapport :
  1. débit (tok/s) selon le nombre d'utilisateurs : MoE vLLM, MoE SGLang, MoE llama.cpp,
     7B vLLM (médiane des 3 runs, fichiers `results/bench/<tag>_c<N>_r<R>.json`, clé
     `output_throughput`) ;
  2. TTFT perçu en barres empilées (embedding, recherche, reranker, TTFT du LLM) pour les
     variantes de `rag/ttft_table.py` (réutiliser sa liste `ROWS`) ;
  3. nombre de passages k : F1 et TTFT selon k (`results/pipeline_topk_prefix.jsonl`) ;
  4. T4 contre A100 : TPOT et TTFT du 9B Q4_K_M et Q8_0.
  Une couleur fixe par moteur ou par modèle sur toutes les figures, axes titrés en
  français, unités. Ne pas modifier `rag/ttft_table.py` ni les résultats.

### Session B : marche à suivre (autre compte FT3)

```bash
ssh ft3                                       # VPN CY Tech allumé
git clone https://github.com/iNeKkaa/HPDA-LLM-RAG.git && cd HPDA-LLM-RAG
./slurm/setup_env.sh                          # une fois, ~15 min (vLLM 0.19.1 dans $STORE/rag_venv)
./slurm/run_topk_prefix.sh                    # B1 : 2 jobs A100 (~30 min chacun)
./slurm/run_spec_decoding.sh                  # B2 : 2 jobs A100 (~40 min chacun)
./slurm/run_rerank.sh                         # B3 : voir les 3 lancements plus haut
./slurm/run_embed_pipeline.sh                 # B4 : 2 jobs A100 (~20 min chacun)
./slurm/run_quant7b.sh                        # B5 : 2 jobs A100 (~40 min chacun)
squeue -u $USER                               # suivi ; sorties dans logs/
python -m rag.summarize                       # résultats une fois les jobs finis
```

- Le modèle (Qwen3.5-35B-A3B-GPTQ-Int4, ~23 Go) se télécharge tout seul au premier job,
  dans le `$STORE` du compte.
- B1 vide le cache de préfixe entre deux valeurs de k pour ne pas fausser la mesure.
- À pousser ensuite (et seulement les fichiers du lot, voir le tableau) :
  `git add <fichiers du lot>`, `git commit -m "Résultats <lot>"`, `git pull --rebase`, `git push`.
- Si un job plante : regarder `logs/<job>.err`, ne pas modifier le code des autres lots,
  prévenir la session A.
- **Ne pas** relancer les expériences déjà faites, ni modifier `results/pipeline.jsonl`,
  `results/bench/` (hors fichiers du lot) ou les scripts de la session A.
