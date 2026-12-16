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
- **session A** : Antoine ;
- **session B** : Nathan (collègue), avec sa session CESGA et Gemini.

Chaque session écrit dans **ses propres fichiers de résultats** : aucun conflit Git possible.
Avant de commencer et avant de pousser : `git pull --rebase`. Ne jamais lancer une tâche
attribuée à l'autre session.

## Phase 2 (17-18/12) : trois configurations par modèle, puis profilage

Chacun prend **un modèle** et cherche, en jouant sur les réglages, **trois configurations** :

| Config | Ce qu'on optimise (1 utilisateur, pipeline, 195 questions) | Garde-fou qualité |
|---|---|---|
| **pro-TTFT** | TTFT perçu p50 le plus bas (embedding + recherche + reranker + TTFT) | F1 au plus 3 points sous la config de référence du modèle |
| **pro-TPOT** | TPOT p50 le plus bas | idem |
| **mid** | bout en bout p50 le plus bas (premier mot + écriture de la réponse) | idem |

| Modèle | Qui | Moteur | Config de référence (déjà mesurée) | Résultats dans |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | **A (Antoine)** | llama.cpp (seul moteur qui le connaît sur FT3) | `llamacpp-qwen4-q4km-engram-ram` : TTFT perçu 252 ms, TPOT 10,4 ms, F1 68,2 | `results/configs_qwen4.jsonl` |
| **Qwen3.5-35B-A3B** | **B (Nathan)** | vLLM (le plus rapide pour ce modèle ici) | `vllm-moe-int4` : TTFT perçu 112 ms, TPOT 6,9 ms, F1 78,5 | `results/configs_qwen35.jsonl` |

Règles communes, pour que les deux modèles restent comparables :
- même pipeline (`rag.pipeline`, 200 questions, 5 d'échauffement, même graine), même A100 ;
- **changer un réglage à la fois** par rapport à la référence, noter l'effet, puis combiner
  les réglages gagnants ;
- tag explicite : `<moteur>-<modèle>-<réglage>`, p. ex. `llamacpp-qwen4-q3kxl-k1` ;
- noter dans le journal la commande exacte de chaque config retenue ;
- le F1 de Qwen4 est pénalisé par son style (phrases complètes) : le garde-fou se compare
  à **sa propre** référence, pas à Qwen3.5.

Une fois les 3 configs trouvées : **profilage** de chacune (où va le temps : prefill,
decode, hors GPU), puis comparaison Qwen4 / Qwen3.5 dans le rapport.

### Tâches A : Qwen4 sur llama.cpp (Antoine)

Leviers, à tester un par un (options vérifiées dans le code de llama.cpp compilé sur FT3) :

| Levier | Joue sur | Comment |
|---|---|---|
| Nombre de passages k (1, 3, 5) | TTFT (prompt plus court) | `rag.pipeline --top-k` |
| Reranker MiniLM, 20 candidats → 1 passage | TTFT sans perdre le bon passage | `--rerank-candidates 20 --top-k 1` |
| Embedding bge-large | qualité (+4 points de F1 sur Qwen3.5 pour +5 ms) | `--embed BAAI/bge-large-en-v1.5` |
| Quantification des poids : UD-Q3_K_XL (19,4 Go), UD-IQ4_XS (20,5), UD-Q4_K_M (23,7, déjà là), UD-Q5_K_M (27,0) | TPOT (octets lus) contre qualité | GGUF unsloth à télécharger dans `$STORE/gguf` |
| Quantification de la table Engram : IQ4_NL (11,5 Go, actuel), Q5_1 (15,4), Q8_0 (21,8) | qualité ; RAM CPU, pas de GPU | dossier `engram/` du dépôt unsloth |
| MTP : la couche « multi-token » de Qwen4 propose plusieurs tokens d'avance | TPOT | `--mtp` + GGUF `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` (1,6 Go) |
| Flash attention | TTFT et TPOT | `--flash-attn` |
| Taille de lot du prefill | TTFT | `--batch-size`, `--ubatch-size` |
| KV cache en 8 bits | TPOT, mémoire | `--cache-type-k q8_0 --cache-type-v q8_0` |
| Une seule requête à la fois | TTFT / TPOT à 1 utilisateur (KV cache plus petit) | `PARALLEL=1` |
| Table Engram en RAM (obligatoire) | tout | `--lazy-mode off` (sinon lue sur disque : TTFT ×3,7) |

### Tâches B : Qwen3.5-35B-A3B sur vLLM (Nathan)

Beaucoup de leviers sont déjà mesurés (lots B1 à B5) : partir de ces résultats.

| Levier | Joue sur | Déjà mesuré |
|---|---|---|
| Nombre de passages k | TTFT | lot B1 : k = 1 donne 55 ms de TTFT, F1 68 |
| Reranker MiniLM, 20 candidats → **1 passage** | TTFT sans perdre le bon passage | **à faire** : `NS=20 TOPK=1 ./slurm/run_rerank.sh` (et Qwen3-Reranker-0.6B : `RERANKER=Qwen/Qwen3-Reranker-0.6B SUFFIX=-qwen3 NS=20 TOPK=1 ./slurm/run_rerank.sh`) |
| Embedding bge-large | qualité | lot B4 : F1 82,2 pour +5 ms |
| MTP (speculative decoding) | TPOT | lot B2 : 6,9 → 4,5 ms, TTFT +7 à 11 ms |
| INT4 (GPTQ) contre FP8 sur 2 GPU | TPOT, mémoire | FP8 : TPOT 6,2 ms mais 2 GPU |
| Taille des morceaux de prefill (chunked prefill) | TTFT | à tester : `--max-num-batched-tokens` |
| CUDA graphs / mode eager | TPOT | défaut = CUDA graphs ; `--enforce-eager` pour comparer |
| Part de mémoire GPU réservée | partage avec l'embedding | `--gpu-memory-utilization` (0,85 aujourd'hui) |

Lancement d'une config : `slurm/vllm.slurm` (Qwen3.5) et `slurm/llamacpp.slurm` (Qwen4)
acceptent `EXTRA_ARGS` (options du serveur), `PIPE_ARGS` (options du pipeline : `--top-k`,
`--rerank-candidates`, `--embed`), `TAG`, `OUT` et `PIPELINE_ONLY=1` (pipeline seul, sans
test de charge : plus rapide pour comparer des configs). Exemple :
```bash
export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 TAG=vllm-moe-int4-rerank20-k1 OUT=results/configs_qwen35.jsonl \
       PIPELINE_ONLY=1 PIPE_ARGS="--rerank-candidates 20 --top-k 1"
sbatch --export=ALL slurm/vllm.slurm
```

### Restent aussi (session A, après les configs)
- Section du rapport « partage de la mémoire GPU entre les composants » (piste de
  l'énoncé non encore traitée) : qui occupe quoi sur les 40 Go, et l'embedding ralenti à
  côté de vLLM (9 → 13-19 ms).
- TensorRT-LLM (cité par l'énoncé) : non testé, à justifier dans le rapport.
- Rapport : plan dans [report/PLAN.md](report/PLAN.md).

## Phase 1 (15-16/12) : fait

| Lot | Session | Commande | Résultats | État |
|---|---|---|---|---|
| Baseline, vLLM, SGLang, denses, FP8, charge 1 → 64 | A | `slurm/vllm.slurm`, `slurm/sglang.slurm` | `results/pipeline.jsonl`, `results/bench/` | fait |
| FAISS de 2 000 à 1 M vecteurs | A | `slurm/faiss_scaling.slurm` | `results/` | fait (1 cas sur 12 manquant) |
| llama.cpp, A100 et T4 | A | `slurm/llamacpp.slurm` | `results/pipeline.jsonl`, `results/bench/llamacpp-*` | fait |
| Qwen4 (Engram sur disque / en RAM CPU) | A | `slurm/llamacpp.slurm` | `results/pipeline.jsonl`, `results/bench/llamacpp-qwen4-*` | fait |
| Profilage / roofline | A | `slurm/profile_vllm.slurm` | `results/profiling/` | fait |
| Nsight Systems sur vLLM | A | `slurm/nsys_vllm.slurm` | – | abandonné : vLLM se fige sous nsys (2 essais) |
| Reranker Qwen3 (0.6B, 4B) contre MiniLM, test sur le top-20 | A | job de test | `docs/JOURNAL.md` | fait |
| Cache de préfixe sur Qwen2.5-7B | A | `slurm/topk_prefix.slurm` | `results/pipeline_topk_prefix.jsonl` | fait : 1 à 4 ms |
| Synthèse TTFT | A | `python -m rag.ttft_table` | `docs/JOURNAL.md` | fait |
| B1. Top-k + cache de préfixe | B | `./slurm/run_topk_prefix.sh` | `results/pipeline_topk_prefix.jsonl` | fait |
| B2. Speculative decoding (MTP) | B | `./slurm/run_spec_decoding.sh` | `results/pipeline_spec.jsonl` | fait |
| B3. Reranker (bge, MiniLM top 3) | B | `./slurm/run_rerank.sh` | `results/pipeline_rerank.jsonl` | fait ; top 1 repris en phase 2 |
| B4. Embedding bge-base / bge-large | B | `./slurm/run_embed_pipeline.sh` | `results/pipeline_embed.jsonl` | fait |
| B5. 7B INT8 / INT4 dans vLLM | B | `./slurm/run_quant7b.sh` | `results/pipeline_quant7b.jsonl` | fait : à INT4 égal, le 7B écrit plus vite que le MoE |
| B6. Figures du rapport | B | `python -m rag.figures` | `docs/figures/` | fait |

### Marche à suivre sur un autre compte FT3

```bash
ssh ft3                                       # VPN CY Tech allumé
git clone https://github.com/iNeKkaa/HPDA-LLM-RAG.git && cd HPDA-LLM-RAG
./slurm/setup_env.sh                          # une fois, ~15 min (vLLM 0.19.1 dans $STORE/rag_venv)
squeue -u $USER                               # suivi ; sorties dans logs/
python -m rag.summarize                       # résultats une fois les jobs finis
```

- Les modèles se téléchargent dans le `$STORE` du compte (les nœuds GPU n'ont pas Internet :
  télécharger depuis le nœud de connexion avant de lancer un job).
- À pousser ensuite, seulement ses propres fichiers : `git add <fichiers>`,
  `git commit -m "..."`, `git pull --rebase`, `git push`.
