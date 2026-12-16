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
| Matériel | A100-PCIE-40GB contre T4 (Turing) : embeddings faits, llama.cpp sur T4 | en cours (Antoine) |
| Top-k et cache de préfixe | k = 1, 3, 5, 10, cache de préfixe vLLM activé / désactivé | **à lancer (collègue, voir ci-dessous)** |
| **Qwen4-35B-A3B** (demande du prof) | GGUF INT4 dans llama.cpp ; table Engram (n-grammes, ~20B paramètres) sur GPU ou en RAM CPU | en cours (Antoine) |
| Profilage | Nsight Systems, roofline (prefill du MoE, quantification sous charge) | à faire (Antoine) |
| Reranker | bge-reranker-base (déjà téléchargé) | à coder, non attribué |

Résultats détaillés et interprétation : [docs/JOURNAL.md](docs/JOURNAL.md).

## Priorité donnée par le prof : le TTFT

Le prof veut un système qui **répond vite au premier utilisateur** : la métrique principale
est le **TTFT** (temps avant le premier token), puis le TPOT. Le RAG pèse sur le TTFT de deux
façons : un coût fixe avant le LLM (embedding + recherche, ~10–15 ms, que l'accélération du
LLM ne réduit pas : loi d'Amdahl) et un prompt rallongé (~20 → ~560 tokens) que le prefill
doit traiter. Il veut aussi Recall@k comme métrique de la recherche, et **Qwen4** dans les
résultats, avec une explication de son poids dans le rapport.

## Répartition du travail (pour ne pas se marcher dessus)

Deux sessions travaillent en parallèle, chacune sur **son propre compte FT3** :
- **session A** : Antoine (ici) ;
- **session B** : collègue, avec sa session CESGA et Gemini.

Chaque lot écrit dans **ses propres fichiers de résultats** : aucun conflit Git possible.
Avant de commencer et avant de pousser : `git pull --rebase`. Ne jamais lancer un lot
attribué à l'autre session.

| Lot | Session | Commande | Écrit uniquement dans | État |
|---|---|---|---|---|
| llama.cpp sur T4 | A | (déjà soumis) | `results/bench/llamacpp-*-t4_*`, `results/pipeline.jsonl` | en cours |
| Qwen4 (Engram sur GPU / en RAM CPU) | A | à venir (`slurm/llamacpp.slurm`) | `results/pipeline.jsonl`, `results/bench/llamacpp-qwen4-*` | en cours |
| Profilage Nsight / roofline | A | à venir | `results/profiling/` | à faire |
| Journal, diapos, documentation, synthèse du rapport | A | – | `docs/`, `README.md` | continu |
| **Top-k + cache de préfixe** | **B** | `./slurm/run_topk_prefix.sh` | `results/pipeline_topk_prefix.jsonl`, `results/answers/vllm-moe-int4-k*`, `logs/topk_*` | **à lancer** |

Quand le lot B est fini et poussé, la session A l'intègre au journal et aux diapos. Le lot
suivant de la session B sera ajouté ici (rien d'autre à lancer d'ici là).

### Lot « top-k + cache de préfixe » : marche à suivre (autre compte FT3)

```bash
ssh ft3                                       # VPN CY Tech allumé
git clone https://github.com/iNeKkaa/HPDA-LLM-RAG.git && cd HPDA-LLM-RAG
./slurm/setup_env.sh                          # une fois, ~15 min (vLLM 0.19.1 dans $STORE/rag_venv)
./slurm/run_topk_prefix.sh                    # soumet 2 jobs A100 (~30 min chacun)
squeue -u $USER                               # suivi ; sorties dans logs/topk_<job>.out
python -m rag.summarize | grep -- "-k"        # résultats une fois les jobs finis
```

- Le modèle (Qwen3.5-35B-A3B-GPTQ-Int4, ~23 Go) se télécharge tout seul au premier job,
  dans le `$STORE` du compte.
- Ce que mesure le lot : pour k = 1, 3, 5, 10 passages, la qualité (Recall@k, EM, F1) et la
  latence (TTFT, bout en bout), avec puis sans cache de préfixe. Le cache est vidé entre
  deux valeurs de k pour ne pas fausser la mesure.
- À pousser ensuite (et seulement ça) :
  `git add results/pipeline_topk_prefix.jsonl results/answers/vllm-moe-int4-k* logs/topk_*.out`
  puis `git commit -m "Résultats top-k et cache de préfixe"`, `git pull --rebase`, `git push`.
- **Ne pas** relancer les expériences déjà faites, ni modifier `results/pipeline.jsonl`,
  `results/bench/` ou les scripts des autres lots.

## Choix des modèles

- **Principal : `Qwen/Qwen3.5-35B-A3B`**, un Mixture of Experts (256 experts, 8 actifs par
  token, ~3B de paramètres actifs). En mémoire c'est un 35B (72 Go en BF16, ne tient pas
  sur une A100-40GB), mais chaque token décodé ne lit que les experts actifs, comme un ~3B.
  Avec plusieurs requêtes, les tokens activent des experts différents et plus de poids
  sont lus : un bon cas d'étude calcul contre mémoire. Seules 10 de ses 40 couches
  utilisent l'attention complète (les autres une attention linéaire) : petit cache KV.
- **Références denses, même génération : `Qwen/Qwen3.5-9B`** (BF16 sur 1 GPU) et
  **`Qwen/Qwen3.5-27B-GPTQ-Int4`** (seules les couches MLP sont en INT4, l'attention reste
  en BF16 : 26,6 Gio sur le GPU, plus que le MoE INT4 ; il faut
  `--language-model-only --max-num-seqs 64` pour qu'il tienne sur une A100 de 40 Go).
  Même famille et même tokenizer que le MoE : un écart de qualité ou de vitesse vient de
  l'architecture (dense ou MoE), pas d'un modèle plus récent.
- **`Qwen/Qwen2.5-7B-Instruct`** : baseline naïve dans transformers ; le même modèle dans
  transformers et dans vLLM isole l'effet du moteur de service. Gardé volontairement.
- Versions quantifiées officielles (GPTQ-Int4, FP8), licence Apache 2.0, accès libre.

## Contraintes matérielles et logicielles

- FT3 : A100-PCIE-40GB (Ampere) et T4 (Turing, partition `viz`). Ampere a des Tensor
  Cores INT8/BF16 mais **pas de FP8 natif** : vLLM exécute les poids FP8 en W8A16.
- Driver 570 = CUDA ≤ 12.8 : vLLM figé en 0.19.1, SGLang en 0.5.10, llama.cpp compilé
  avec le module `cuda/12.8.0`.

## Organisation

```text
rag/
├── data.py           corpus SQuAD + questions avec vérité terrain
├── retriever.py      modèle d'embedding + index FAISS (CPU/GPU)
├── prompt.py         prompt commun à tous les générateurs
├── generator_hf.py   baseline transformers, TTFT / TPOT exacts
├── generator_api.py  client OpenAI-compatible (vLLM, SGLang, llama.cpp)
├── metrics.py        EM, F1, Recall@k, MRR
├── eval_retrieval.py benchmark de la recherche (qualité + latence)
├── pipeline.py       RAG de bout en bout, latence par étape
└── summarize.py      résumé des résultats bruts
slurm/                installation et jobs FT3
results/              résultats bruts (JSONL, JSON)
logs/                 sorties des jobs, gardées comme preuves
docs/                 journal et documentation
```

## Exécution sur FT3

```bash
./slurm/setup_env.sh                                   # une fois
sbatch slurm/baseline.slurm                            # recherche + baseline transformers
sbatch --export=ALL,MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4,TAG=vllm-moe-int4 slurm/vllm.slurm
python -m rag.summarize                                # résumé des résultats
```

Les autres jobs (SGLang, llama.cpp, T4, FAISS, embeddings) donnent leur commande en tête
de leur fichier `.slurm`.
