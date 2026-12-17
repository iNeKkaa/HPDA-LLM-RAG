# Contexte du projet (pour les assistants de code et les nouveaux membres)

Projet PAH « Déploiement IA HPML », CY Tech ING3 2026–2027, sujet **LLM + RAG**.
Rendu : **rapport détaillé + code documenté, au plus tard le 20 décembre 2026**.

Le but n'est **pas** de construire une application, mais d'**étudier et optimiser la
partie GPU** d'un système RAG complet : définir le besoin et les métriques, mesurer
la latence de chaque étape, comparer quantifications, moteurs de service
(vLLM, SGLang, llama.cpp...), recherche vectorielle sur GPU, et vérifier que la
qualité ne se dégrade pas. L'énoncé insiste sur la justification des choix et la
rigueur de la mesure.

Ce qu'on a fait sur le code (leviers testés, corrections) : [docs/CODE.md](docs/CODE.md).
Le journal détaillé (décisions, résultats, problèmes rencontrés) est dans
[docs/JOURNAL.md](docs/JOURNAL.md). Le lire avant de modifier quoi que ce soit.

## Le système mesuré

```
question → embedding (bge-small) → recherche FAISS (top 3) → prompt ~560 tokens
         → LLM : prefill (TTFT) puis décodage (TPOT) → réponse courte
```

- Données : SQuAD v1.1. Corpus = paragraphes uniques de la validation, questions avec
  le bon paragraphe (Recall@k, MRR) et la bonne réponse (EM, F1). Même jeu pour toutes
  les variantes (graine fixe).
- Modèle principal : `Qwen/Qwen3.5-35B-A3B` (MoE, 256 experts, 8 actifs, ~3B actifs).
- Références denses de même génération : `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-27B-GPTQ-Int4`.
- `Qwen/Qwen2.5-7B-Instruct` : baseline naïve dans transformers (effet du moteur).
  **Volontaire, ne pas le retirer** : même modèle dans transformers et dans vLLM, c'est ce
  qui mesure l'effet du moteur (22,2 → 12,6 ms par token). Il ne sert pas aux comparaisons
  de qualité entre modèles (génération plus ancienne : on utilise les Qwen3.5 pour ça).

## Organisation du code

```text
rag/data.py           corpus + questions SQuAD avec vérité terrain
rag/retriever.py      embedding + index FAISS (Flat / IVF-PQ, CPU / GPU)
rag/prompt.py         prompt commun à tous les générateurs
rag/generator_hf.py   baseline transformers, boucle de décodage écrite à la main (TTFT/TPOT exacts)
rag/generator_api.py  client OpenAI-compatible (vLLM, SGLang, llama.cpp), mesure en streaming
rag/metrics.py        EM, F1, Recall@k, MRR
rag/eval_retrieval.py benchmark de la recherche seule
rag/pipeline.py       RAG de bout en bout, latence par étape + qualité
rag/summarize.py      résumé des résultats bruts (médiane des runs) : python -m rag.summarize
rag/reranker.py       reranker cross-encoder optionnel (--rerank-candidates du pipeline)
rag/profile_requests.py  requêtes envoyées pendant le profilage (slurm/profile_vllm.slurm)
rag/kernels.py        temps GPU par famille de noyaux, à partir des traces du profileur
rag/roofline.py       roofline A100 à partir de results/profiling/kernels.jsonl
rag/gpu_gaps.py       décomposition du TTFT à partir d'une trace Nsight Systems
rag/ttft_table.py     tableau de synthèse orienté TTFT : python -m rag.ttft_table
rag/configs.py        phase 2 : choix des configs pro-TTFT / pro-TPOT / mid d'un modèle
rag/figures.py        figures du rapport (docs/figures/) : python -m rag.figures
rag/calib.py          texte de calibration de l'imatrix (quantification maison)
rag/finetune.py       fine-tuning LoRA de Qwen4 (train) et fusion dans les safetensors (merge)
slurm/                scripts FT3 (installation, jobs)
results/              résultats bruts (JSONL, JSON de vllm bench)
logs/                 sorties des jobs SLURM gardées comme preuves
```

## Exécution sur FT3 (CESGA)

- Connexion : `ssh ft3` (compte `curso368`), **VPN obligatoire**.
- GPU : uniquement des **A100-PCIE-40GB** (Ampere, pas de FP8 natif).
- Driver 570 = CUDA ≤ 12.8 : **vLLM est bloqué en 0.19.1** et **SGLang en 0.5.10**
  (versions suivantes compilées pour CUDA 13, ne tournent pas).
- Règle SLURM : **32 CPU par GPU** demandé (64 pour 2 GPU), sinon le job est refusé.
- Quota HOME 20 Go : caches pip, Hugging Face, vLLM, triton dans `$STORE`.
- Environnements : `$STORE/rag_venv` (vLLM + client RAG), `$STORE/sglang_venv` (serveur SGLang).

```bash
./slurm/setup_env.sh            # une fois
./slurm/setup_sglang.sh         # une fois
sbatch slurm/baseline.slurm     # recherche + baseline HF
sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/vllm.slurm
sbatch --gres=gpu:a100:2 --cpus-per-task=64 --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-FP8,TP=2,TAG=vllm-moe-fp8-tp2 slurm/vllm.slurm
sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=sglang-moe-int4 slurm/sglang.slurm
sbatch slurm/faiss_scaling.slurm
```

Un job = le serveur en arrière-plan + attente de `/health` + le client sur `localhost`
+ arrêt du serveur (trap). Chaque job écrit dans `results/` (une ligne JSON par run).

## Règles à respecter

- **Méthode de mesure** : échauffement avant de mesurer ; 3 runs par palier de charge ;
  graine différente par run (sinon le cache de préfixe fausse le TTFT) ; même client
  pour tous les moteurs ; `torch.cuda.synchronize()` avant de lire l'horloge.
- **Synchroniser le code vers FT3 sans écraser les résultats** :
  `git archive main | ssh ft3 'tar -xf - -C ~/HPDA-LLM-RAG --exclude=results --exclude=logs'`
- Ne jamais réutiliser un résultat dont la méthode a changé : le déplacer dans un
  sous-dossier (`results/bench/first_run_no_warmup/`, `results/bench/same_seed/`).
- Code simple et commenté, pas de sur-ingénierie (demande du groupe).
- Commits au nom de leur auteur, sans ligne de co-auteur d'outil.
- Plusieurs personnes poussent sur `main` : `git pull --rebase` avant de commencer et avant
  de pousser. Tout en français (docs, commentaires, messages de commit) ; le prompt envoyé
  au LLM reste en anglais (évaluation SQuAD en anglais).
