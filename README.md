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
| Embedding | bge-small, bge-base, bge-large ; A100 et T4 | fait : bge-large +4 points de F1 pour +5 ms dans le pipeline |
| Recherche vectorielle | FAISS CPU / GPU, Flat / IVF-PQ, de 2k à 1M vecteurs, entraînement GPU | fait ; cuVS non testé (Python ≥ 3.12 requis : un module python/3.14.0 existe en fait sur FT3, trouvé le 17/12) |
| LLM principal | Qwen3.5-35B-A3B (MoE, ~3B actifs) : GPTQ-Int4 sur 1 A100, FP8 sur 2 A100 | fait |
| LLM de référence | Qwen3.5-9B BF16, Qwen3.5-27B GPTQ-Int4 ; Qwen2.5-7B pour l'effet du moteur | fait |
| Moteur de service | transformers (baseline), vLLM, SGLang, llama.cpp (sur A100) | fait |
| Quantification | BF16, FP8, INT8 (Q8_0, GPTQ), INT4 (GPTQ, AWQ, Q4_K_M) | fait : à INT4 égal, le 7B dense écrit plus vite que le MoE (5,8 contre 6,9 ms) |
| Matériel | A100-PCIE-40GB contre T4 (Turing) : embeddings et llama.cpp | fait : décodage 4× plus lent sur T4 (bande passante) |
| Top-k et cache de préfixe | k = 1, 3, 5, 10, cache de préfixe vLLM activé / désactivé | fait (session B) : k = 3 meilleur compromis TTFT ; cache de préfixe non mesurable sur le MoE hybride |
| **Qwen4-35B-A3B** (demande du prof) | GGUF INT4 dans llama.cpp ; table Engram (n-grammes, ~20B paramètres) lue sur disque à la demande ou chargée en RAM CPU | fait (Antoine) : en RAM, TTFT 242 ms contre 899 sur disque |
| Profilage | profileur PyTorch de vLLM, roofline (`python -m rag.roofline`) | fait (Antoine) : prefill du MoE à 13 % du pic |
| Reranker | N candidats reclassés, top 3 ou top 1 gardés ; bge, MiniLM, Qwen3 0.6B/4B | fait : MiniLM sur 20 candidats, F1 78,5 → 81,2 pour +13 ms ; Qwen3 aussi précis mais 124-495 ms ; top 1 en phase 2 |
| Speculative decoding | tête MTP de Qwen3.5, 1 ou 3 tokens proposés d'avance | fait (session B) : décodage −35 % sur du vrai RAG, TTFT +10 ms |
| **Phase 2 : 3 configs par modèle** | pro-TTFT, pro-TPOT, mid pour Qwen4 (A) et Qwen3.5 (B), puis charge et profilage | fait : reranker → 1 passage = meilleur levier, le MTP s'effondre sous charge (voir plus bas) |
| **Quantification maison** (demande du prof) | Qwen4 en Q4_K_M à partir du BF16, avec et sans notre imatrix SQuAD, contre le preset unsloth | **fait** : notre imatrix 69,8 F1, sans imatrix 64,5, unsloth 68,2 (voir Phase 3) |
| **Fine-tuning LoRA** (demande du prof) | Qwen4 sur SQuAD train, fusion, puis notre INT4 | **fait** : F1 69,8 → 81,6, EM 49,2 → 74,9 (voir Phase 3) |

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
| Même 7B INT4 (AWQ), vLLM | 70 ms | 12 ms | **99 ms** | **1,45×** | 72,6 |
| MoE 35B-A3B INT4, vLLM (k = 3) | 112 ms | 14 ms | 133 ms | 1,07× | 78,5 |
| MoE, 1 seul passage (k = 1) | 69 ms | 14 ms | 102 ms | 1,40× | 68,2 |
| MoE + reranker MiniLM, 20 candidats | 125 ms | 27 ms | 148 ms | 0,97× | 81,2 |
| MoE + embedding bge-large | 120 ms | 19 ms | 140 ms | 1,02× | 82,2 |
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
- **La qualité s'achète en quelques ms avant le premier mot** : bge-large (+4 points de F1,
  +5 ms) ou reranker MiniLM (+3 points, +13 ms). Le TTFT du LLM ne bouge pas (toujours 3
  passages) ; seul le coût du RAG augmente.
- **À INT4 égal, le 7B dense bat le MoE en vitesse** (TPOT 5,8 contre 6,9 ms, premier mot 58
  contre 98 ms) : l'avance du MoE en TPOT venait de la quantification. Le MoE apporte la
  qualité (+6 points de F1).
- Speculative decoding et 2 GPU allongent le TTFT : ils servent la génération ou la
  mémoire, pas le premier mot.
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

## Phase 2 (17-18/12) : trois configurations par modèle, puis charge et profilage

### Bilan (fait)

| Modèle · config | Réglage | TTFT perçu | TPOT | Bout en bout | F1 | Débit à 64 utilisateurs |
|---|---|---|---|---|---|---|
| Qwen4 · référence | k = 3 | 258 ms | 10,4 ms | 340 ms | 68,2 | 188 tok/s |
| Qwen4 · **pro-TTFT** | reranker 20 → 1 + lot de prefill 1024 | **152 ms** | 10,4 ms | 233 ms | 69,5 | **327 tok/s** |
| Qwen4 · **pro-TPOT** | MTP 3 | 265 ms | **7,2 ms** | 331 ms | 68,6 | 96 tok/s |
| Qwen4 · **mid** | reranker 20 → 1 + MTP 2 | 162 ms | 7,7 ms | **221 ms** | 69,3 | 131 tok/s |
| Qwen3.5 · référence | k = 3 | 112 ms | 7,0 ms | 134 ms | 77,9 | 846 tok/s |
| Qwen3.5 · **pro-TTFT** | k = 2 | **68 ms** | 6,9 ms | 104 ms | 75,5 | 1 188 tok/s |
| Qwen3.5 · **pro-TPOT** | reranker 10 → 1 + MTP 3 | 86 ms | **4,4 ms** | 111 ms | 81,0 | 651 tok/s |
| Qwen3.5 · **mid** | reranker 5 → 1 | 75 ms | 6,9 ms | 108 ms | 80,4 | **1 503 tok/s** |

(1 utilisateur, p50, 195 questions ; débit : médiane de 3 runs, prompts à la longueur réelle de
chaque config. Détails : `docs/JOURNAL.md` et `results/configs_qwen4.jsonl`, `results/configs_qwen35.jsonl`.)

- **Mêmes conclusions sur deux modèles et deux moteurs** : envoyer moins de texte, mieux choisi
  (reranker → 1 passage), gagne en TTFT, en qualité et en débit ; le MTP gagne à 1 utilisateur et
  divise le débit par 2 à 3 sous charge.
- **L'écart Qwen4 / Qwen3.5 sous charge vient surtout du moteur** : même Qwen3.5, vLLM débite ~4×
  plus que llama.cpp à 64 utilisateurs (846 contre 218 tok/s) ; à moteur égal, Qwen4 n'est que
  ~14 % sous Qwen3.5 (188 contre 218). L'écart de qualité (F1 68 contre 79), lui, vient du modèle.

### Le but

Chacun prend **un modèle** et cherche, en jouant sur les réglages, **trois configurations** :

| Config | Ce qu'on optimise (1 utilisateur, pipeline, 195 questions) |
|---|---|
| **pro-TTFT** | TTFT perçu p50 le plus bas (embedding + recherche + reranker + TTFT du LLM) |
| **pro-TPOT** | TPOT p50 le plus bas |
| **mid** | bout en bout p50 le plus bas (premier mot + écriture de la réponse) |

**Garde-fou qualité** : une config n'est retenue que si son F1 est au plus **3 points sous
celui de la référence du modèle**. Le choix se fait avec le même script des deux côtés :
`python -m rag.configs <fichier> --ref <tag de la référence>`.

| Modèle | Qui | Moteur | Référence (déjà mesurée) | Résultats dans |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | **A (Antoine)** | llama.cpp (seul moteur qui le connaît sur FT3) | TTFT perçu 252 ms, TPOT 10,4 ms, F1 68,2 | `results/configs_qwen4.jsonl` |
| **Qwen3.5-35B-A3B** | **B (Nathan)** | vLLM (le plus rapide pour ce modèle ici) | TTFT perçu 112 ms, TPOT 6,9 ms, F1 78,5 | `results/configs_qwen35.jsonl` |

L'angle de chaque modèle dans le rapport :
- **Qwen3.5** : jusqu'où pousser un MoE sur un moteur de service optimisé (vLLM) pour le
  premier utilisateur, sans perdre en qualité.
- **Qwen4** : comment **déployer une architecture nouvelle** sur un GPU. Sa table Engram
  (11,5 Go) vit en RAM CPU : où la placer, comment la quantifier, est-ce que sa couche MTP
  aide. Ça couvre la piste de l'énoncé « partage de la mémoire entre les composants »
  (ici entre GPU et CPU). Son F1 est pénalisé par son style (phrases complètes) : on le
  compare à **sa propre** référence, pas à Qwen3.5.

### Les règles communes (pour que les deux modèles restent comparables)

1. Même pipeline (`rag.pipeline`, 200 questions, 5 d'échauffement, même graine), même A100.
2. **Remesurer la référence dans la même série** (tag `...-ref`), puis **changer un seul
   réglage à la fois**.
3. Combiner ensuite les réglages gagnants, et mesurer chaque combinaison.
4. Tag explicite : `<moteur>-<modèle>-<réglage>`, p. ex. `llamacpp-qwen4-k1`.
5. Pipeline seul (`PIPELINE_ONLY=1`) pendant la recherche : plus rapide.
6. **Les 3 configs finales passent ensuite le test de charge** (1 → 64 utilisateurs, même
   commande sans `PIPELINE_ONLY`) : le besoin du projet parle de plusieurs utilisateurs, et
   à 1 utilisateur le TPOT est déjà loin de la limite de 50 ms.
7. Puis **profilage** des 3 configs finales : où va le temps (prefill, décodage, hors GPU).
   llama.cpp : Nsight Systems (`nsys profile` sur `llama-server` : pas de processus Python
   séparé, contrairement à vLLM où nsys a bloqué). vLLM : profileur PyTorch
   (`slurm/profile_vllm.slurm`, qui a marché).
8. Noter dans [docs/JOURNAL.md](docs/JOURNAL.md) la commande exacte de chaque config retenue.

### Calendrier

| Quand | Quoi |
|---|---|
| 17/12 | recherche des configs (un réglage à la fois, puis combinaisons) |
| 18/12 matin | mesure des quantifications maison ; fine-tuning et mesure du modèle fine-tuné |
| 18/12 après-midi | **gel des expériences** ; résultats dans le journal ; rédaction |
| 19/12 | rapport et figures |
| 20/12 | relecture et rendu |

### Lancer une config

`slurm/llamacpp.slurm` (Qwen4) et `slurm/vllm.slurm` (Qwen3.5) acceptent :
`EXTRA_ARGS` (options du serveur), `PIPE_ARGS` (options du pipeline : `--top-k`,
`--rerank-candidates`, `--embed`), `TAG`, `OUT`, `PIPELINE_ONLY=1`. llama.cpp accepte aussi
`PARALLEL` (requêtes servies à la fois) et `CTX` (taille du KV cache en tokens).
Exemple pour Qwen3.5 :
```bash
export MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 OUT=results/configs_qwen35.jsonl PIPELINE_ONLY=1
TAG=vllm-moe-int4-ref sbatch --export=ALL slurm/vllm.slurm
TAG=vllm-moe-int4-rr20-k1 PIPE_ARGS="--rerank-candidates 20 --top-k 1" sbatch --export=ALL slurm/vllm.slurm
```

### Tâches A : Qwen4 sur llama.cpp (Antoine)

Série 1, sans téléchargement : `./slurm/run_qwen4_configs.sh` (9 jobs : référence, k = 1,
k = 5, reranker → 1 passage, MTP, gros lots de prefill, flash attention coupée, KV cache
8 bits, 1 requête à la fois). Options vérifiées dans le code de llama.cpp compilé sur FT3.

| Levier | Joue sur | Comment |
|---|---|---|
| Nombre de passages k (1, 3, 5) | TTFT (prompt plus court) | `PIPE_ARGS="--top-k 1"` |
| Reranker MiniLM, 20 candidats → 1 passage | TTFT sans perdre le bon passage | `PIPE_ARGS="--rerank-candidates 20 --top-k 1"` |
| Embedding bge-large | qualité | `PIPE_ARGS="--embed BAAI/bge-large-en-v1.5"` |
| MTP : la couche « multi-token » de Qwen4 propose des tokens d'avance | TPOT | `--spec-type draft-mtp --spec-draft-n-max 2` (couche déjà dans nos GGUF ; une version plus récente existe : `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2 Go, avec `-md`) |
| Taille de lot du prefill (défaut 512 tokens, nos prompts en font ~560) | TTFT | `--ubatch-size 1024` (2048 : 13 Go de tampons de calcul, mémoire GPU insuffisante) |
| Flash attention (défaut : auto) | TTFT, TPOT | `--flash-attn on` / `off` |
| KV cache en 8 bits | TPOT, mémoire | `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` |
| Une seule requête servie à la fois | TTFT / TPOT à 1 utilisateur | `PARALLEL=1 CTX=4096` |
| Quantification des poids : UD-Q3_K_XL (19,4 Go), UD-IQ4_XS (20,5), UD-Q4_K_M (23,7, actuel), UD-Q5_K_M (27,0) | TPOT contre qualité | série 2, à télécharger depuis `unsloth/Qwen4-35B-A3B-GGUF` dans `$STORE/gguf` |
| Quantification de la table Engram : IQ4_NL (11,5 Go, actuel), Q5_1 (15,4), Q8_0 (21,8) | qualité ; RAM CPU seulement | série 2, dossier `engram/` du même dépôt |
| Table Engram en RAM | tout | **toujours** `--lazy-mode off` (sinon lue sur disque : TTFT ×3,7) |

### Tâches B : Qwen3.5-35B-A3B sur vLLM (Nathan)

Beaucoup de leviers sont déjà mesurés (lots B1 à B5) : repartir de ces résultats, puis
remesurer la référence et les meilleurs réglages dans `results/configs_qwen35.jsonl`.

| Levier | Joue sur | Déjà mesuré / comment |
|---|---|---|
| Nombre de passages k | TTFT | lot B1 : k = 1 → 55 ms de TTFT, F1 68 (hors garde-fou) |
| Reranker MiniLM, N candidats → **1 passage** | TTFT sans perdre le bon passage | fait : 5, 10 et 20 candidats ; 5 → 1 retenu pour mid |
| Embedding bge-large | qualité | lot B4 : F1 82,2 pour +5 ms |
| MTP (speculative decoding) | TPOT | lot B2 : 6,9 → 4,5 ms, TTFT +7 à 11 ms (voir `slurm/run_spec_decoding.sh`) |
| INT4 (GPTQ) contre FP8 sur 2 GPU | TPOT, mémoire | FP8 : TPOT 6,2 ms, mais 2 GPU |
| Taille des morceaux de prefill (chunked prefill) | TTFT | à tester : `EXTRA_ARGS="--max-num-batched-tokens 2048"` (et 8192) |
| CUDA graphs / mode eager | TPOT | défaut = CUDA graphs ; `EXTRA_ARGS="--enforce-eager"` pour comparer |
| Part de mémoire GPU réservée par vLLM | partage du GPU avec l'embedding (13 à 19 ms à côté de vLLM, 9 seul) | `GPU_UTIL=0.70` contre 0,85 (défaut) |

### Restent aussi (session A)
- Section du rapport « partage de la mémoire GPU entre les composants » (piste de
  l'énoncé) : qui occupe quoi sur les 40 Go, l'embedding ralenti à côté de vLLM, la table
  Engram de Qwen4 en RAM CPU.
- TensorRT-LLM (cité par l'énoncé) : non testé, à justifier dans le rapport.
- Rapport : plan dans [report/PLAN.md](report/PLAN.md). Le prof demande, pour chaque partie,
  une explication de ce que les résultats montrent (pas seulement les chiffres) : base dans
  [docs/FICHE.md](docs/FICHE.md).
- Support pour l'oral (25 slides, définitions, résultats, questions probables) : artifact
  « Support oral : LLM + RAG sur GPU ».

## Phase 3 (17-18/12) : quantification maison et fine-tuning de Qwen4 (demande du prof)

Le prof demande de quantifier nous-mêmes en INT4 au lieu de prendre le preset, puis de
fine-tuner. On le fait sur Qwen4, avec llama.cpp. Session B : même démarche sur Qwen3.5 (à voir).

**Ce que contient Qwen4** (`model.safetensors.index.json`) : 40 blocs, dont 30 à attention
linéaire et 10 à attention classique ; dans chaque bloc un MoE de 256 experts (+ 1 partagé) ;
une table Engram (n-grammes, 41 Go en BF16) ; une couche MTP. Total BF16 : 113 Go.

### Quantification maison (`slurm/quantize_qwen4.slurm`, puis `slurm/run_qwen4_quant.sh`)

Quantification **après entraînement** (aucun poids n'apprend) : le BF16 est arrondi en
Q4_K_M par `llama-quantize`. Trois versions mesurées avec la config de référence
(195 questions SQuAD *validation*, top-3, mode `PIPELINE_ONLY`) :

| Version | Ce qu'elle isole | Taille | F1 | EM | TTFT p50 | TPOT p50 |
|---|---|---|---|---|---|---|
| Preset unsloth UD-Q4_K_M | leur imatrix + précision variable par couche | 35,2 Go | 68,2 | 47,2 | 243 ms | 10,4 ms |
| Maison, **avec notre imatrix** | calibration sur notre tâche : 400 prompts RAG de SQuAD *train* (`rag/calib.py`) | 36,1 Go | **69,8** | **49,2** | 268 ms | 9,7 ms |
| Maison, sans imatrix | arrondi naïf | 36,1 Go | 64,5 | 43,6 | 242 ms | 9,3 ms |

**Ce que ça montre.**
- L'arrondi naïf coûte cher : **-5,3 points de F1** par rapport à la même quantification
  calibrée. Sans imatrix, chaque bloc de 32 poids est arrondi comme si tous comptaient
  autant ; les poids qui reçoivent les grosses entrées sont abîmés autant que les autres.
- Notre calibration, faite sur notre propre tâche, fait un peu mieux que le preset unsloth
  (+1,6 F1, +2 EM), qui est calibré sur du texte générique. Sur 195 questions, cet écart
  représente quelques réponses : on le lit comme « au moins aussi bon », pas comme une victoire
  nette. L'écart avec l'arrondi naïf, lui, est trois fois plus grand.
- La vitesse ne dépend pas de la calibration : les deux fichiers maison ont le même format et
  la même taille à quelques octets près. Les écarts de TTFT/TPOT (±25 ms, ±1 ms) viennent des
  conditions de chaque job (nœud, charge), pas du fichier.
- Le rappel@3 est le même partout (87,2 %) : seule la génération change, la recherche non.
- Conséquence pour la suite : le modèle fine-tuné sera quantifié avec notre imatrix.

- L'imatrix mesure, en faisant lire des exemples au modèle BF16, quels poids reçoivent les
  entrées les plus fortes ; l'arrondi protège ensuite ces poids-là. C'est de l'inférence, pas
  un entraînement.
- Sur Qwen4, la calibration ne couvre qu'une partie du modèle : ~97 % des experts ont été
  activés par nos prompts, et la table Engram (une table qu'on lit, sans produit matriciel)
  n'a pas d'imatrix. On s'attendait donc à un petit écart ; il est en fait de 5 points (voir
  plus haut) : ce qui est calibré (attention, experts actifs) pèse le plus dans la réponse.
- Trois problèmes réglés, documentés dans le script : chargement par `mmap` trop lent depuis le
  Store (→ `--load-mode none`, puis copie du BF16 sur le disque local du nœud) ; `llama-imatrix`
  plante quand les experts restent en RAM et le reste va sur GPU (tenseurs copiés renommés
  « CUDA0#… ») → imatrix sur CPU seul, GPU caché (`CUDA_VISIBLE_DEVICES=""`).
- Résultats : `results/quant_qwen4.jsonl` ; comparaison :
  `python -m rag.configs results/quant_qwen4.jsonl --ref llamacpp-qwen4-quant-unsloth`.

### Fine-tuning LoRA (`rag/finetune.py`, `slurm/finetune.slurm`)

- **LoRA**, pas QLoRA : les 256 experts d'une couche forment un seul tenseur 3D, que
  bitsandbytes ne compresse pas ; les couches BF16 (~68 Gio) sont réparties sur 2 A100 de 40 Go et la table Engram (41 Go) reste en RAM CPU.
- Greffes sur l'attention seulement (`q/k/v/o_proj`, `linear_attn.in_proj_qkv/out_proj`) ;
  experts, routeur, Engram et MTP gelés. r = 16, alpha = 32, lr 2e-4, batch effectif 16,
  1 époque sur 1 000 exemples SQuAD *train* (11,3 M paramètres entraînés, 0,02 %), perte sur
  la réponse seulement. Évaluation sur
  SQuAD *validation* (articles différents) : on mesure la généralisation.
- Un seul job fait toute la chaîne sur le disque NVMe local du nœud (780 Go) : téléchargement
  des poids HF (5 min 30), entraînement, fusion directe dans les safetensors, conversion GGUF
  (`convert_hf_to_gguf.py`, qui gère Qwen4), quantification avec notre imatrix. On ne garde que
  l'adaptateur (`$STORE/finetune/`) et le GGUF INT4 (`$STORE/gguf/maison/`).
- Environnement : venv séparé en Python 3.14 (`slurm/setup_ft_env.sh`, `$LUSTRE/ft_venv`),
  car transformers ≥ 5.26 (Qwen4) exige Python ≥ 3.11 et un venv garde la version de Python
  qui l'a créé.
- Durée (job 12712888, 1 h 08) : téléchargement 5 min 30, chargement ~5 min, entraînement
  26 min (1,6 s par exemple), fusion < 1 min, conversion GGUF ~13 min, INT4 ~5 min.
- Mesure : `slurm/run_qwen4_lora.sh 1000`, mêmes conditions que la quantification maison.

**Résultat** (195 questions SQuAD *validation*, articles jamais vus à l'entraînement, config de
référence k = 3, même quantification Q4_K_M avec notre imatrix des deux côtés) :

| Version | F1 | EM | Réponse moyenne | TTFT p50 | TPOT p50 | Bout en bout p50 |
|---|---|---|---|---|---|---|
| Notre INT4, sans fine-tuning | 69,8 | 49,2 | 7,8 mots | 278 ms | 9,7 ms | 349 ms |
| **Notre INT4 + LoRA (1 000 exemples)** | **81,6** | **74,9** | **2,7 mots** | 254 ms | 10,6 ms | **291 ms** |

**Ce que ça montre.**
- **+11,8 F1, +25,7 EM.** Qwen4 passe devant le meilleur Qwen3.5 (80,4 à 81,0 F1).
- Le gain vient surtout du **format** : le modèle répondait juste, mais en phrases (« The British
  East India Company was established in 1599. »). Il a appris le style de SQuAD : l'extrait
  exact du passage (« 1599 »). D'où l'EM, qui exige le mot pour mot, qui gagne deux fois plus
  que le F1. 65 questions s'améliorent, 11 se dégradent, 119 ne bougent pas.
- Réponses 3 fois plus courtes : moins de tokens à générer, donc **bout en bout −58 ms**, à
  TTFT et TPOT inchangés.
- **Ce qu'on perd** : les réponses à F1 nul passent de 20 à 27. Sans fine-tuning, quand la
  recherche ne ramène pas le bon passage (~13 % des questions), le modèle répondait « le
  contexte ne le dit pas ». Après, il donne toujours un extrait, même faux (« Huguenot Memorial
  Bridge » pour une église) : SQuAD n'a que des questions avec réponse dans le texte, le modèle a
  désappris l'abstention. Pour un vrai service, il faudrait ajouter au jeu d'entraînement des
  questions sans réponse (comme SQuAD 2.0).
- La perte d'entraînement est restée bruitée (0,35 → 0,14 → 0,36 → 0,21 : moyenne sur 16
  questions seulement, partie déjà basse) : c'est la mesure sur la validation qui tranche.
- Pas de sur-apprentissage visible : les questions de validation viennent d'articles absents
  de l'entraînement. C'est une **spécialisation à la tâche** (format SQuAD), pas du par cœur.

**Les 3 configs retenues, refaites sur le modèle fine-tuné** (`CONFIGS=1 slurm/run_qwen4_lora.sh
1000`, mêmes réglages qu'en phase 2 ; « avant » = preset unsloth, mesures de la phase 2) :

| Config | TTFT perçu p50 | TPOT p50 | Bout en bout p50 | F1 avant → après |
|---|---|---|---|---|
| Référence (k = 3) | 254 ms | 10,6 ms | 291 ms | 68,2 → **81,6** |
| pro-TTFT (reranker → 1 passage, lot 1024) | **163 ms** | 10,6 ms | 204 ms | 69,5 → **82,7** |
| pro-TPOT (MTP 3) | 271 ms | **8,9 ms** | 302 ms | 68,6 → **81,6** |
| mid (reranker → 1 passage, MTP 2) | 162 ms | 7,9 ms | **197 ms** | 69,3 → **82,7** |

- Le fine-tuning s'ajoute aux réglages de la phase 2 sans les gêner : +12 à +13 F1 sur les trois.
  Les leviers restent les mêmes (reranker pour le TTFT, MTP pour le TPOT).
- **mid** devient la meilleure config sur tous les critères : 197 ms de bout en bout (219 avant,
  grâce aux réponses plus courtes), 82,7 F1.
- Le MTP fait un peu moins bien qu'avant (TPOT 8,9 ms en MTP 3, contre 7,2 ms sur le preset) :
  avec des réponses de ~5 tokens, il y a peu de tokens à deviner d'avance, et la couche MTP n'a
  pas été fine-tunée (elle propose dans le style du modèle d'origine ; 66 % des tokens proposés
  acceptés). Le TPOT compte peu ici : la réponse entière ne fait que quelques tokens.

### Tâches B, phase 3 : Qwen3.5-35B-A3B (Nathan), marche à suivre

**Ce que B a déjà fait (étape 5)** : comparaison de formats **téléchargés** de Qwen3.5-35B-A3B
(BF16, FP8 et GPTQ INT4 officiels de Qwen, AWQ INT4 de QuantTrio ; W8A8 de RedHatAI planté au
démarrage) : l'INT4 ne coûte rien en F1 sur le MoE. Utile pour la piste INT8/INT4/FP8 de
l'énoncé, mais ce n'est pas la demande du prof : quantifier **nous-mêmes**, puis fine-tuner.

**Même démarche que A (Qwen4), outils de l'écosystème vLLM** :

| | A : Qwen4 sur llama.cpp | B : Qwen3.5-35B-A3B sur vLLM |
|---|---|---|
| Preset de comparaison | unsloth UD-Q4_K_M (GGUF) | GPTQ INT4 officiel de Qwen (déjà mesuré) |
| Outil de quantification maison | `llama-quantize` + `llama-imatrix` | **llm-compressor** (format compressed-tensors, lu par vLLM) |
| Version naïve / calibrée | Q4_K_M sans / avec imatrix | W4A16 sans calibration (RTN) / **GPTQ** calibré |

**L'équivalent de l'imatrix côté B, c'est la calibration de GPTQ.** Les deux font lire nos 400
prompts SQuAD au modèle BF16 pour mesurer la taille des entrées de chaque couche. L'imatrix n'en
garde que la moyenne des carrés par colonne (quels poids pèsent lourd) et l'utilise pour pondérer
l'arrondi. GPTQ garde la matrice complète X·Xᵀ (comment les entrées varient ensemble) et, après
avoir arrondi une colonne de poids, **corrige les colonnes suivantes** pour compenser l'erreur.
Même idée, GPTQ va plus loin. Les deux sont de la calibration (inférence), pas de l'entraînement.
Utiliser **le même texte de calibration** (`rag/calib.py`) des deux côtés : la comparaison A / B
reste propre.
| Fine-tuning | LoRA BF16 sur 2 A100 (Engram en RAM), attention seulement | pareil (`rag/finetune.py` presque réutilisable) |

Point commun : les 256 experts de chaque couche sont fusionnés en un tenseur 3D
(`mlp.experts.gate_up_proj`), donc **pas de QLoRA** (bitsandbytes ne traite que les couches
linéaires). llm-compressor, lui, devrait savoir quantifier ces experts : le checkpoint W8A8 de
RedHatAI (auteurs de llm-compressor) en est issu. À confirmer au premier essai.

**Étapes** (résultats dans `results/quant_qwen35.jsonl` et `results/finetune_qwen35.jsonl`) :
1. **Environnement** : venv séparé pour ne pas casser vLLM dans `rag_venv` (même raison que
   `slurm/setup_ft_env.sh`) : `torch`, `transformers`, `llmcompressor`, `peft`, `datasets`.
   Si `llmcompressor` ne s'installe pas en Python 3.14, créer ce venv avec `module load python/3.10.8`.
2. **Quantification maison** de `Qwen/Qwen3.5-35B-A3B` (BF16, déjà en cache) avec llm-compressor,
   1 A100 (le modèle est traité couche par couche, le reste attend en RAM : `--mem` ≥ 160G) :
   - **sans calibration** : `QuantizationModifier(scheme="W4A16", targets="Linear", ignore=[...])` ;
   - **calibrée** : `GPTQModifier`, même schéma, sur notre texte
     (`python -m rag.calib --out calib.txt --n 400`, SQuAD *train*, jamais les questions du test) ;
   - `ignore` : `lm_head`, le routeur (`mlp.gate`), la couche MTP et l'encodeur d'images ;
   - vérifier dans le log que **tous les experts** reçoivent des tokens de calibration (sur Qwen4,
     ~97 % seulement l'ont été : à comparer).
3. **Mesure** avec `slurm/vllm.slurm` (`MODEL=<dossier quantifié>`) : config de référence (k = 3),
   puis les 3 configs finales ; comparaison au GPTQ officiel et au BF16 (déjà mesurés à l'étape 5).
4. **Fine-tuning LoRA** : partir de `rag/finetune.py` (même prompt, perte sur la réponse seulement,
   SQuAD *train* ; évaluation sur *validation*). Adapter `TARGETS` aux noms des couches d'attention
   de Qwen3.5 (lire `model.safetensors.index.json`). BF16 = 70 Go : plusieurs A100
   (`--gres=gpu:a100:N`, **12 CPU par GPU** au-delà d'un GPU). Les nœuds à 4 GPU sont rares :
   **se coordonner avec A** pour ne pas les demander en même temps.
5. **Fusion** (`python -m rag.finetune merge`), puis quantification du modèle fusionné avec
   l'étape 2 (calibrée) et mesure : F1 avant / après, et le gain survit-il à l'INT4.
   En option : l'adaptateur LoRA servi à la volée par vLLM (`--enable-lora`), si vLLM le permet
   pour ce modèle, pour mesurer ce que coûte un adaptateur non fusionné en TTFT et TPOT.
6. **Plan B** si llm-compressor ou LoRA coince sur les experts fusionnés : même démarche sur
   **Qwen3.5-9B** (dense, MLP classique, déjà en cache), où GPTQ et QLoRA sont standards.
7. Journal + `git pull --rebase` avant de pousser, comme d'habitude.

**Limites de stockage sur FT3** : Store 500 Go et 300 000 fichiers ; Lustre ~50 Go en pratique ;
disque local des nœuds GPU 780 Go, effacé à la fin du job.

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
