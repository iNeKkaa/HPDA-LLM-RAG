# HPDA 2026 – Optimisation GPU d'un système LLM + RAG

Projet PAH « Déploiement IA HPML », CY Tech ING3, 2026-2027.
Auteurs : Antoine Metz (@iNeKkaa), Nathan Poireault (@poireaultn), Thierry Berard (@ThryB64).

On étudie la partie GPU d'un assistant de questions-réponses RAG : embedding de la question,
recherche des passages (FAISS), éventuellement reranking, puis génération de la réponse par
un LLM. L'objectif est de réduire le temps avant le premier mot (TTFT) et le temps par token
(TPOT) sans perdre en qualité, sur les A100 du cluster FT3 (CESGA).

Deux modèles MoE de 35 milliards de paramètres ont été étudiés en parallèle :
Qwen4-35B-A3B servi par llama.cpp (Antoine) et Qwen3.5-35B-A3B servi par vLLM (Nathan).

- Rapport : [report/rapport.tex](report/rapport.tex) (PDF : [report/rapport.pdf](report/rapport.pdf))
- Journal des expériences, avec le détail des résultats et des problèmes rencontrés :
  [docs/JOURNAL.md](docs/JOURNAL.md)
- Description du code : [docs/CODE.md](docs/CODE.md)

## Résultats principaux

Mesures sur une A100-PCIE-40GB, 1 utilisateur, médianes sur 195 questions SQuAD.

| Modèle et moteur | Configuration | TTFT perçu | TPOT | Bout en bout | F1 | EM |
|---|---|---|---|---|---|---|
| Qwen2.5-7B, transformers (référence naïve) | k = 3 | 62 ms | 22,2 ms | 143 ms | 74,5 | – |
| Qwen3.5-35B-A3B INT4, vLLM | k = 3 | 112 ms | 7,0 ms | 134 ms | 77,9 | – |
| Qwen4-35B-A3B INT4, llama.cpp | k = 3 | 258 ms | 10,4 ms | 340 ms | 68,2 | 47,2 |
| Qwen4, notre INT4 + LoRA | reranker 20 → 1, MTP 2 | 162 ms | 7,9 ms | 197 ms | 82,7 | 77,4 |
| Qwen3.5, notre INT4 + LoRA | bge-large, reranker 5 → 1 | – | – | 103 ms | 85,8 | 80,0 |

Les autres résultats (moteurs, FAISS, T4 contre A100, configurations de la phase 2, tests de
charge, quantification maison, fine-tuning) sont dans le rapport et dans le journal.

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| `rag/` | pipeline RAG et mesures (`pipeline.py`), recherche, reranker, métriques, profilage, quantification et fine-tuning, scripts de tableaux et de figures |
| `slurm/` | installation des environnements et jobs Slurm de chaque expérience |
| `results/` | résultats bruts : une ligne JSON par run (`*.jsonl`), réponses générées (`answers/`), tests de charge (`bench/`), profilage |
| `logs/` | sorties des jobs Slurm (le numéro de job est dans le nom du fichier) |
| `docs/` | journal, description du code, figures |
| `report/` | rapport |

## Reproduire les résultats

### 1. Environnement

Tout a été exécuté sur FT3 : GPU A100-PCIE-40GB (quelques T4 sur la partition `viz` pour
la comparaison de matériel). Points à connaître :

- Le pilote NVIDIA de FT3 (570) limite à CUDA 12.8. C'est ce qui fixe les versions : vLLM
  0.19.1, SGLang 0.5.10, torch 2.10. Les versions plus récentes sont compilées pour CUDA 13
  et ne tournent pas.
- Les nœuds GPU n'ont pas accès à Internet : les modèles doivent être téléchargés depuis le
  nœud de connexion avant de lancer les jobs.
- Règle Slurm de FT3 : 32 CPU par GPU jusqu'à 2 GPU. Les scripts la respectent déjà.
- Stockage : le HOME est petit (20 Go), donc les environnements et les caches sont dans
  `$STORE` (500 Go, 300 000 fichiers) ou `$LUSTRE`.

### 2. Installation

Depuis la racine du dépôt, sur le nœud de connexion :

```bash
git clone https://github.com/iNeKkaa/HPDA-LLM-RAG.git && cd HPDA-LLM-RAG
./slurm/setup_env.sh          # environnement principal (Python 3.10, vLLM 0.19.1) : $STORE/rag_venv
./slurm/setup_sglang.sh       # SGLang 0.5.10 (comparaison des moteurs) : $STORE/sglang_venv
./slurm/setup_ft_env.sh       # fine-tuning (Python 3.14, transformers >= 5.26) : $LUSTRE/ft_venv
bash slurm/setup_quant_env.sh # quantification de Qwen3.5 (llm-compressor) : $LUSTRE/quant_venv
```

llama.cpp est compilé dans `$STORE/llama.cpp` (version utilisée : commit `1a7536a` du
15/12/2026) :

```bash
module load cesga/2020 python/3.10.8 gcc/12.3.0 cuda/12.8.0
git clone https://github.com/ggml-org/llama.cpp "$STORE/llama.cpp" && cd "$STORE/llama.cpp"
git checkout 1a7536a
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;80" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16
```

### 3. Modèles

Les modèles Hugging Face (Qwen2.5-7B, Qwen3.5, embeddings, rerankers) sont téléchargés dans
`$STORE/hf_cache` par `hf download <modèle>`, ou par les scripts qui en ont besoin. Les
fichiers GGUF de llama.cpp vont dans `$STORE/gguf` :

| Fichier dans `$STORE/gguf` | Source |
|---|---|
| `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` | `unsloth/Qwen4-35B-A3B-GGUF` (preset INT4) |
| `BF16/Qwen4-35B-A3B-BF16-0000{1,2,3}-of-00003.gguf` | même dépôt, dossier `BF16` (point de départ de notre quantification) |
| `Qwen3.5-9B-{BF16,Q8_0,Q4_K_M}.gguf`, `Qwen3.5-35B-A3B-Q4_K_M.gguf` | dépôts GGUF unsloth de Qwen3.5 |
| `maison/*.gguf` | produits par nos jobs de quantification et de fine-tuning (voir plus bas) |

Pour Qwen4, le tokenizer est celui du dépôt `Qwen/Qwen4-35B-A3B` (sous-dossier
`tokenizer-compat`), à télécharger aussi.

### 4. Protocole commun

- Données : SQuAD v1.1, téléchargé automatiquement par `datasets`. Le corpus est formé des
  2 067 paragraphes de la validation ; 200 questions tirées avec la graine 0, dont les 5
  premières servent d'échauffement et ne sont pas mesurées. Le split *train* sert uniquement à
  la calibration et au fine-tuning.
- Génération gloutonne (température 0) : les réponses sont reproductibles à moteur, modèle et
  réglages égaux.
- Chaque job ajoute une ligne dans un fichier `results/*.jsonl`, identifiée par un tag
  (`<moteur>-<modèle>-<réglage>`). Les réponses sont gardées dans `results/answers/<tag>.jsonl`.
- Les latences varient d'un job à l'autre (jusqu'à ±25 ms de TTFT selon le nœud) : pour
  comparer deux réglages, la référence est remesurée dans la même série de jobs.

### 5. Commandes par expérience

Toutes les commandes se lancent depuis la racine du dépôt. Les scripts `run_*.sh` soumettent
plusieurs jobs d'un coup ; leur en-tête décrit les variantes lancées.

| Expérience | Commande | Résultats |
|---|---|---|
| Référence transformers (Qwen2.5-7B) | `sbatch slurm/baseline.slurm` | `results/pipeline.jsonl` |
| vLLM, pipeline + charge 1 → 64 utilisateurs | `sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/vllm.slurm` | `results/pipeline.jsonl`, `results/bench/` |
| SGLang | `sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=sglang-moe-int4 slurm/sglang.slurm` | idem |
| llama.cpp (A100, ou T4 avec `-p viz --gres=gpu:t4:1`) | voir l'en-tête de `slurm/llamacpp.slurm` | idem, `results/bench/llamacpp-*` |
| Modèles d'embedding (A100 et T4) | `sbatch slurm/retrieval_models.slurm` | `results/retrieval_models.jsonl` |
| FAISS de 2 000 à 1 M vecteurs | `sbatch slurm/faiss_scaling.slurm` | `results/faiss_scaling*.jsonl` |
| Profilage et roofline | `sbatch slurm/profile_vllm.slurm`, puis `python -m rag.roofline` | `results/profiling/` |
| Top-k et cache de préfixe | `./slurm/run_topk_prefix.sh` | `results/pipeline_topk_prefix.jsonl` |
| Décodage spéculatif MTP | `./slurm/run_spec_decoding.sh` | `results/pipeline_spec.jsonl` |
| Reranker | `./slurm/run_rerank.sh` | `results/pipeline_rerank.jsonl` |
| Embedding dans le pipeline | `./slurm/run_embed_pipeline.sh` | `results/pipeline_embed.jsonl` |
| Qwen2.5-7B INT8 / INT4 | `./slurm/run_quant7b.sh` | `results/pipeline_quant7b.jsonl` |
| Phase 2, Qwen4 : séries 1 à 3, puis charge | `./slurm/run_qwen4_configs.sh 1` (puis `2`, `3`, `4`) | `results/configs_qwen4.jsonl` |
| Phase 2, Qwen3.5 : séries 1 à 4 | `./slurm/run_qwen35_configs.sh`, `run_qwen35_serie2.sh`, `run_qwen35_serie3.sh`, `run_qwen35_k2_combos.sh`, `run_qwen35_affinage.sh`, `run_qwen35_serie4.sh` | `results/configs_qwen35.jsonl` |
| Formats de poids de Qwen3.5 | `./slurm/run_qwen35_quants.sh all` | `results/quants_qwen35.jsonl` |
| Quantification maison de Qwen4 | `J=$(sbatch --parsable slurm/quantize_qwen4.slurm)` puis `./slurm/run_qwen4_quant.sh $J` | `results/quant_qwen4.jsonl` |
| Quantification maison de Qwen3.5 | `./slurm/run_qwen35_quant_maison.sh` | `results/quant_qwen35.jsonl` |
| Fine-tuning LoRA de Qwen4 (à faire après la quantification maison, dont il réutilise l'imatrix) | `J=$(sbatch --parsable --time=03:00:00 --export=ALL,N=1000 slurm/finetune.slurm)` puis `./slurm/run_qwen4_lora.sh 1000 $J` et `CONFIGS=1 ./slurm/run_qwen4_lora.sh 1000` | `results/quant_qwen4.jsonl` |
| Fine-tuning LoRA de Qwen3.5 | `./slurm/run_qwen35_finetune.sh` | `results/finetune_qwen35.jsonl` |

Durées indicatives : 20 à 40 minutes par job de mesure ; environ 1 h 10 pour la chaîne complète
du fine-tuning de Qwen4 (téléchargement, entraînement, fusion, conversion, quantification) ;
2 à 4 heures pour la quantification maison.

### 6. Recalculer les tableaux et les figures

À partir des fichiers de `results/`, sans GPU :

```bash
source $STORE/rag_venv/bin/activate
python -m rag.summarize                                   # résumé de tous les runs
python -m rag.ttft_table                                  # décomposition du TTFT perçu
python -m rag.configs results/configs_qwen4.jsonl --ref llamacpp-qwen4-ref
python -m rag.configs results/quant_qwen4.jsonl --ref llamacpp-qwen4-quant-unsloth
python -m rag.configs results/configs_qwen35.jsonl --ref vllm-moe-int4-ref
python -m rag.figures                                     # figures de docs/figures/
```

Le rapport se compile avec `pdflatex rapport.tex` (deux fois) dans `report/`.

## Limites connues

- Nsight Systems n'a pas pu être utilisé sur vLLM (le serveur se bloque sous `nsys`) ; le
  profilage repose sur le profileur PyTorch.
- TensorRT-LLM et cuVS n'ont pas été testés (incompatibles avec CUDA 12.8 et Python 3.10 sur
  FT3).
- Un seul jeu de données (SQuAD v1.1) et 195 questions mesurées : un écart de 1 à 2 points de F1
  reste dans le bruit.
