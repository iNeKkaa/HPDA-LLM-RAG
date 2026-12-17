# Ce qu'on a fait sur le code, et pourquoi

Document de référence pour le groupe et pour le rapport. Le journal
([JOURNAL.md](JOURNAL.md)) raconte les expériences dans l'ordre ; ici on décrit
**le code, les leviers d'optimisation testés et les corrections apportées**.

Rappel du sujet : on n'optimise pas une application, on étudie **la partie GPU d'un
système RAG** : où part le temps, quels leviers le réduisent, et à quel coût en qualité.

## 1. Le système et ce que mesure chaque étape

```
question ─► embedding (bge-small, GPU) ─► recherche FAISS (top 3) ─► prompt ~560 tokens
         ─► LLM : prefill (calcul du prompt, TTFT) ─► décodage token par token (TPOT)
```

| Étape | Limitée par | Métrique |
|---|---|---|
| Embedding de la question | lancement des noyaux, CPU (à 1 requête) | ms par requête |
| Recherche vectorielle | mémoire (Flat) ou calcul approché (IVF-PQ) | ms, Recall@k |
| Prefill | **calcul** (beaucoup de tokens en parallèle) | TTFT (temps avant le 1er token) |
| Décodage | **bande passante mémoire** (tous les poids relus à chaque token) | TPOT (temps par token) |
| Réponse | – | EM, F1 (SQuAD) |

Toute la suite se lit avec ce tableau : un levier qui réduit les octets lus accélère le
décodage, un levier qui réduit les calculs accélère le prefill.

## 2. Le code, fichier par fichier

Code volontairement court (~900 lignes de Python en tout), sans framework RAG (pas de LangChain) :
on veut chronométrer chaque étape nous-mêmes.

| Fichier | Rôle | Point d'implémentation important |
|---|---|---|
| `rag/data.py` | corpus et questions SQuAD avec vérité terrain | même jeu (graine fixe) pour toutes les variantes |
| `rag/retriever.py` | embedding + index FAISS | Flat ou IVF-PQ, CPU ou GPU ; vecteurs aléatoires ajoutés pour l'étude d'échelle ; **IVF-PQ entraîné sur le GPU** quand l'index y est |
| `rag/prompt.py` | prompt commun | le même pour tous les moteurs |
| `rag/generator_hf.py` | baseline transformers | **boucle de décodage écrite à la main** (pas `generate()`) pour mesurer TTFT et TPOT exactement |
| `rag/generator_api.py` | client des serveurs (vLLM, SGLang, llama.cpp) | streaming : TTFT = arrivée du 1er token, TPOT = temps restant / tokens restants ; `enable_thinking=False` |
| `rag/metrics.py` | EM, F1, Recall@k, MRR | normalisation officielle SQuAD |
| `rag/eval_retrieval.py` | benchmark de la recherche seule | latence à 1 requête (p50/p95) + débit en lot, mémoire, threads FAISS |
| `rag/pipeline.py` | RAG de bout en bout | latence par étape (p50/p95/p99), qualité, **réponses enregistrées** dans `results/answers/` |
| `rag/summarize.py` | résumé des résultats bruts | médiane des 3 runs par palier |
| `rag/reranker.py` | reranker cross-encoder (option `--rerank-candidates N`) | FP16 ; temps chronométré comme une étape à part (`rerank_s`) |
| `rag/profile_requests.py` | requêtes envoyées pendant le profilage | vraies requêtes RAG ; phase prefill (1 token) ou décodage (128 tokens) |
| `rag/kernels.py` | temps GPU par famille de noyaux | lit les traces du profileur PyTorch de vLLM ; classement par motif dans le nom du noyau |
| `rag/roofline.py` | roofline A100 | FLOPs et octets lus calculés à partir des poids réels (safetensors) |
| `rag/gpu_gaps.py` | décomposition du TTFT (Nsight Systems) | calcul GPU, GPU en attente du CPU, temps hors GPU, requête par requête |
| `rag/ttft_table.py` | synthèse orientée TTFT | TTFT perçu = embedding + recherche + reranker + TTFT du LLM ; speedup contre la baseline |
| `rag/configs.py` | phase 2 : choix des 3 configs d'un modèle | même règle pour Qwen4 et Qwen3.5 : meilleur TTFT perçu / TPOT / bout en bout, F1 au plus 3 points sous la référence |
| `slurm/run_qwen4_configs.sh` | phase 2, Qwen4 : séries 1 à 4 | un réglage llama.cpp ou pipeline à la fois, puis combinaisons et test de charge des 3 configs |
| `rag/calib.py` | texte de calibration de l'imatrix | 400 prompts RAG au format du pipeline, tirés de SQuAD *train* (jamais les questions du test) |
| `slurm/quantize_qwen4.slurm` | quantification maison de Qwen4 | imatrix sur CPU (GPU caché), puis `llama-quantize` Q4_K_M avec et sans imatrix ; BF16 copié sur le disque local |
| `slurm/run_qwen4_quant.sh` | mesure des 3 Q4_K_M de Qwen4 | preset unsloth, maison avec et sans imatrix, même config de référence |
| `rag/finetune.py` | fine-tuning LoRA de Qwen4 et fusion | LoRA sur l'attention (les experts fusionnés en un tenseur 3D empêchent le QLoRA) ; fusion W + (alpha/r)·B·A directement dans les safetensors |
| `slurm/finetune.slurm` | chaîne complète du fine-tuning | téléchargement, LoRA sur 2 A100 (Engram en RAM), fusion, GGUF, notre INT4, sur le disque local du nœud |
| `slurm/setup_ft_env.sh` | venv de fine-tuning | Python 3.14 (module FT3) pour transformers ≥ 5.26 |
| `slurm/*.slurm` | une expérience = un job | le job lance le serveur, attend `/health`, lance le client, arrête le serveur |

Règles de mesure codées partout : `torch.cuda.synchronize()` avant de lire l'horloge,
requêtes d'échauffement non comptées, percentiles et pas seulement la moyenne.

## 3. Les leviers d'optimisation testés

Chiffres sur A100-PCIE-40GB sauf mention contraire. Détails et tableaux complets dans le
journal.

### 3.1 Moteur de service (même modèle)

| Opération | Résultat |
|---|---|
| transformers → **vLLM** (Qwen2.5-7B BF16) | TPOT 22,2 → 12,6 ms (×1,8). vLLM atteint ~78 % de la bande passante, transformers ~44 % |
| vLLM ↔ **SGLang** (MoE INT4, 9B BF16) | égalité à 1 utilisateur ; SGLang meilleur jusqu'à 16 ; au-delà SGLang limite les requêtes en cours (TPOT bas, file d'attente), vLLM garde plus de débit |
| vLLM ↔ **llama.cpp** (GGUF) | décodage équivalent à 1 utilisateur (MoE : 6,6 contre 7,5 ms), prefill ~2× plus lent ; sous charge vLLM sert ~4× plus (846 contre 218 tok/s à 64 utilisateurs) |

### 3.2 Quantification (réduire les octets lus par token)

| Opération | Résultat |
|---|---|
| MoE en **GPTQ-INT4** sur 1 GPU | 21 Gio de poids ; TPOT 6,9 ms |
| MoE en **FP8** sur 2 GPU (tensor parallel) | TPOT 6,2 ms mais 2 GPU : deux fois moins efficace par GPU. Sur Ampere le FP8 n'est qu'un format de stockage (W8A16) |
| 9B dans llama.cpp : **BF16 → Q8_0 (INT8) → Q4_K_M (INT4)** | à 1 utilisateur TPOT 13,6 → 9,0 → 7,5 ms ; sous charge l'inverse (312 → ~215 tok/s, la déquantification coûte du calcul) ; F1 62,9 → 63,6 → 59,7 : INT8 sans perte, INT4 −3 points |

### 3.3 Architecture du modèle

| Opération | Résultat |
|---|---|
| **MoE** Qwen3.5-35B-A3B (3B actifs) contre denses Qwen3.5 9B et 27B | le MoE est le plus rapide à 1 utilisateur et le meilleur en qualité (F1 78,1 contre 75,6 et 63,1) ; face au 27B, 4× plus de débit sous charge |

### 3.4 Recherche vectorielle

| Opération | Résultat |
|---|---|
| index **sur GPU** (Flat) | inutile à 2k vecteurs ; à 1M : 123 → 5 ms par requête |
| **IVF-PQ** (approché) | ~0,3 ms quelle que soit la taille, mais Recall@1 0,686 → ~0,55–0,58 |
| **entraînement IVF-PQ sur GPU** | 31 min → 15 s à 1M vecteurs |
| modèle d'embedding small / base / large | à 1 requête, small et base coûtent pareil (~8 ms) ; base +1,5 point de Recall@1 ; large 2× plus lent |

### 3.5 Réglages des serveurs (pour tenir sur une A100 ou mesurer juste)

| Réglage | Pourquoi |
|---|---|
| `--gpu-memory-utilization 0.85` (vLLM), `--mem-fraction-static 0.80` (SGLang) | laisser de la place à l'embedding et à FAISS sur le même GPU |
| `--language-model-only --max-num-seqs 64` (27B) | sans encodeur d'images et avec au plus 64 requêtes, le 27B tient en mémoire |
| `--dtype float16` + `SGLANG_MAMBA_CONV_DTYPE=float16` (SGLang, MoE GPTQ) | les échelles GPTQ sont en FP16, tout le calcul doit l'être |
| `--kv-unified` (llama.cpp) | sinon chaque requête est limitée à 1 024 tokens, les prompts RAG longs sont refusés |
| `--cache-ram 0` (llama.cpp) | sinon ~220 Mio copiés en RAM à chaque requête : TTFT de 1–2 s à 1 utilisateur |

## 4. Corrections de la méthode de mesure

Chaque biais trouvé a été corrigé et les anciens résultats **archivés, pas supprimés** :

| Biais | Effet observé | Correction | Archive |
|---|---|---|---|
| pas d'échauffement | palier 16 anormal (TTFT p99 8,5 s) | requêtes d'échauffement avant de mesurer | `results/bench/first_run_no_warmup/` |
| même graine à chaque run | prompts déjà en cache de préfixe : 7B à 1 410 tok/s au lieu de 920 | graine différente par run | `results/bench/same_seed/` |
| test de charge contre un serveur mort | fichiers remplis de zéros | le job vérifie que le serveur vit | `results/bench/failed/` |
| cache de prompts en RAM de llama.cpp | TTFT gonflés, courbes incohérentes | `--cache-ram 0` | `results/bench/llamacpp_prompt_cache/` |
| index IVF-PQ « GPU » entraîné sur CPU | construction aussi lente que sur CPU | copie sur GPU avant l'entraînement | `results/faiss_scaling_run1.jsonl` |

Et une précaution d'interprétation : l'**EM** dépend du style de réponse (le 9B répond
par des phrases justes, que l'EM compte fausses). Le **F1** sert à comparer des modèles
différents ; l'EM seulement des variantes d'un même modèle.

## 5. Adaptations à FT3

| Contrainte | Ce qu'on a changé |
|---|---|
| driver 570 = CUDA ≤ 12.8 | versions figées : vLLM 0.19.1, SGLang 0.5.10, llama.cpp compilé avec le module `cuda/12.8.0` (sm75 + sm80) |
| 32 CPU par GPU obligatoires | `--cpus-per-task=32` (64 pour 2 GPU) |
| HOME de 20 Go | caches pip, Hugging Face, vLLM, triton dans `$STORE` |
| dossier temporaire différent à chaque job | caches de compilation dans `$STORE` (sinon vLLM plante au job suivant) |
| nvcc par défaut en CUDA 11.2 | `module load cuda/12.8.0` pour SGLang (noyaux compilés au démarrage) |
| T4 : partition `viz`, 1 GPU et 2 jobs par utilisateur | comparaison A100 / T4 sur ce qui tient en 16 Go (9B INT4 et INT8, embeddings) |
| pas de Python ≥ 3.12 | cuVS non testé (`cuvs-cu12` l'exige) : à justifier dans le rapport |

## 6. Reproduire une expérience

```bash
ssh ft3 && cd ~/HPDA-LLM-RAG
./slurm/setup_env.sh                       # une fois (vLLM + client)
sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/vllm.slurm
# résultats : results/pipeline.jsonl, results/bench/<tag>_c<utilisateurs>_r<run>.json
python -m rag.summarize                    # résumé
```

Les commandes de chaque job (SGLang, llama.cpp, T4, FAISS, embeddings) sont en tête du
fichier `.slurm` correspondant.
