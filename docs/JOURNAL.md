# Journal du projet

Ordre chronologique. Chaque entrée : ce qui a été fait, pourquoi, et ce qu'on en retient.
Les chiffres viennent de `results/` (A100-PCIE-40GB, FT3).

## Couverture du sujet (point au 15/12 au soir)

| Demande du sujet | État | Où / comment |
|---|---|---|
| Besoin, scénario, métriques | fait | README (assistant multi-utilisateurs, cibles TTFT/TPOT/qualité) |
| Latence par étape | fait | `rag/pipeline.py` : embedding, recherche, prefill (TTFT), décodage (TPOT) |
| Justifier le LLM | fait | MoE contre denses Qwen3.5-9B / 27B de même génération |
| Justifier le modèle d'embedding | fait | bge-small / base / large, qualité contre latence (`slurm/retrieval_models.slurm`) |
| Comparer les moteurs (vLLM, SGLang, llama.cpp) | fait (A100) | `slurm/llamacpp.slurm`, compilé sur FT3 pour sm75 + sm80 |
| Quantification INT8, INT4, FP8 | fait | 9B dans llama.cpp : BF16, Q8_0 (INT8), Q4_K_M (INT4) ; pas de checkpoint INT8 officiel pour vLLM |
| Recherche vectorielle GPU (FAISS GPU, cuVS) | FAISS fait ; **cuVS non fait** | `cuvs-cu12` exige Python ≥ 3.12 ; FT3 a en fait un module python/3.14.0 (vu le 17/12, voir plus haut) : faisable dans un venv séparé |
| Qualité préservée par les optimisations | fait | EM/F1/Recall pour chaque variante ; réponses enregistrées dans `results/answers/` |
| Comparer des GPU d'architectures différentes | embeddings faits, **llama.cpp en cours** | FT3 a des **T4** (Turing, partition `viz`, 1 GPU et 2 jobs max par utilisateur) : le MoE (22 Go) et le 9B BF16 (18 Go) ne tiennent pas sur 16 Go ; comparaison sur le 9B Q4_K_M et Q8_0 |
| Bonus : Nsight / roofline | roofline faite ; **Nsight abandonné** | roofline : prefill du MoE à 13 % du pic ; Nsight : vLLM se fige au démarrage sous `nsys launch` (2 essais, voir plus bas) |

## 17 décembre 2026

### Moteur ou modèle ? Séparer les deux écarts (session A)

Le résumé de la phase 2 Qwen3.5 (session B) compare « Qwen3.5 + vLLM » à « Qwen4 + llama.cpp »
(4,6× de débit à 64 utilisateurs). Cela mélange deux causes. La mesure de la phase 1 du même
Qwen3.5 sous llama.cpp les sépare (test de charge, prompts de 700 tokens, tok/s, médiane de 3 runs) :

| Utilisateurs | Qwen3.5 / vLLM | Qwen3.5 / llama.cpp | Qwen4 / llama.cpp |
|---|---|---|---|
| 1 | 111 | 98 | 73 |
| 4 | 293 | 170 | 133 |
| 16 | 634 | 199 | 172 |
| 64 | 846 | 218 | 188 |

- **À même modèle, vLLM débite ~4× plus que llama.cpp sous charge** : batching continu sur
  KV cache paginé, noyaux INT4 Marlin pour les experts, CUDA graphs (sans eux, TPOT ×10 : config
  `eager` de la session B). llama.cpp vise 1 utilisateur : slots fixes, noyaux GGUF moins efficaces
  en décodage groupé. À 1 utilisateur l'écart est faible (TPOT 7,6 contre 7,0 ms).
- **À même moteur, Qwen4 n'est que ~14 % sous Qwen3.5.** L'écart des courbes vient surtout du
  moteur, et Qwen4 n'avait pas le choix : vLLM 0.19.1 ne le prend pas en charge.
- **L'écart de qualité, lui, vient du modèle** : F1 68,2 (Qwen4) contre 78,8 (Qwen3.5), même moteur.
- Les deux sessions arrivent aux mêmes conclusions sur deux moteurs (reranker → 1 passage = levier
  TTFT et qualité ; le MTP gagne à 1 utilisateur et s'effondre sous charge ; prompt court = débit).

### Phase 2 Qwen3.5, étape 5 (session B) : combinaisons autour de k = 2 et formats de poids

Combinaisons (`results/configs_qwen35.jsonl`, 1 utilisateur) : `large-rr5-k1` (bge-large +
reranker 5 → 1) donne le meilleur F1 de toutes les configs, **82,8**, pour 81 ms de TTFT perçu ;
`rr5-k1-mtp3` : TPOT 4,5 ms, 84 ms ; `rr10-k2` est plus lent (TPOT 10,2 ms, à revérifier).

Formats de poids **téléchargés** (presets), sur les configs finales (`results/quants_qwen35.jsonl`,
TTFT du LLM seul, sans le RAG) :

| Format | GPU | TTFT LLM (k = 2) | TPOT | F1 k = 2 | F1 rr5-k1 | F1 large-rr5-k1 |
|---|---|---|---|---|---|---|
| BF16 | 2 | 114 ms | 6,4 ms | 74,8 | 79,9 | – |
| FP8 (W8A16) | 2 | 55 ms | 6,2 ms | 74,6 | 80,2 | 82,6 |
| GPTQ INT4 (officiel) | 1 | 54 ms | 6,9 ms | 74,9 | 80,5 | 82,7 |
| AWQ INT4 (QuantTrio) | 1 | 55 ms | 7,1 ms | 75,1 | 79,2 | 82,2 |
| INT8 W8A8 (RedHatAI) | 2 | – | – | – | – | – |

- **L'INT4 ne coûte rien en qualité sur ce MoE** (F1 à ± 1 point du BF16), et tient sur 1 GPU.
- Le BF16 sur 2 GPU a un TTFT doublé (communication entre GPU à chaque couche).
- W8A8 : le serveur vLLM meurt au démarrage (job 12685533), cause à lire dans le `.err`.
- Ce sont des presets : la quantification maison demandée par le prof reste à faire côté B.

### Python 3.14 sur FT3 : le blocage « Python 3.10 » était faux

FT3 fournit `python/3.14.0` derrière `module load spack/system` (vu avec `module spider python`).
Un venv garde la version de Python qui l'a créé : on ne « met pas à jour » `rag_venv` (3.10), on
crée un second venv (`slurm/setup_ft_env.sh`, `$LUSTRE/ft_venv` : torch 2.10, transformers
5.27.1, peft, bitsandbytes). Conséquence : transformers ≥ 5.26 (Qwen4) devient utilisable, et
cuVS (Python ≥ 3.12) aussi.

Limites de stockage découvertes : Store 500 Go et **300k fichiers** (282k utilisés) ; Lustre
limité à ~50 Go en pratique (« Disk quota exceeded » à 49 Go) ; disque local NVMe des nœuds
GPU : 780 Go (`$TMPDIR`, effacé en fin de job).

### Quantification maison de Qwen4 (`slurm/quantize_qwen4.slurm`)

Demande du prof : quantifier nous-mêmes en INT4 au lieu du preset unsloth. Point de départ :
le GGUF BF16 (112,8 Go : transformer 71,8 + table Engram 41,0). Trois versions Q4_K_M comparées :
sans imatrix (arrondi naïf), avec **notre imatrix** (400 prompts RAG au format du pipeline, tirés
de SQuAD *train* : `rag/calib.py`), et le preset unsloth UD-Q4_K_M (leur imatrix + précision
variable par couche). But : savoir ce que coûte l'INT4, ce qu'apporte une calibration sur notre
tâche, et maîtriser la chaîne qui servira au modèle fine-tuné (sans preset).

Déroulé (job 12686032, 31 min) : copie du BF16 sur le disque local du nœud (11 min), imatrix
sur CPU (100 passes de 512 tokens, ~11 min, ~97 % des experts vus), deux `llama-quantize`
(~5 min chacun, 34 396 Mio, 5,12 bits par poids en moyenne).

| Version (195 questions, top-3) | F1 | EM | TTFT p50 | TPOT p50 |
|---|---|---|---|---|
| Preset unsloth UD-Q4_K_M | 68,2 | 47,2 | 243 ms | 10,4 ms |
| Maison avec notre imatrix | **69,8** | **49,2** | 268 ms | 9,7 ms |
| Maison sans imatrix | 64,5 | 43,6 | 242 ms | 9,3 ms |

- L'imatrix vaut 5,3 points de F1 : c'est elle, plus que le format Q4_K_M, qui fait la qualité
  de l'INT4. Plus que prévu, vu que l'Engram et ~3 % des experts ne sont pas calibrés.
- Notre calibration sur la tâche égale ou dépasse un peu le preset générique d'unsloth (+1,6 F1,
  dans la marge de 195 questions).
- Vitesse identique (mêmes format et taille) : les écarts de latence sont du bruit entre jobs.

### Fine-tuning LoRA de Qwen4 (`rag/finetune.py`, `slurm/finetune.slurm`)

Ce que contient Qwen4 (`model.safetensors.index.json`) : 40 blocs, dont 30 à attention linéaire
(`linear_attn`) et 10 à attention classique (`self_attn`, 1 sur 4) ; dans chaque bloc un MLP MoE
(256 experts + 1 expert partagé + routeur) ; la table Engram (couche d'indice 1) ; une couche MTP à part.

- **Pas de QLoRA** : les 256 experts d'une couche forment un seul tenseur 3D
  (`mlp.experts.gate_up_proj`) ; bitsandbytes ne compresse que les couches linéaires, les experts
  (~90 % des poids) resteraient en BF16. On fait du LoRA sur le modèle BF16 : couches
  (~68 Gio) sur 2 A100 (0-19 / 20-39), table Engram en RAM CPU (FT3 : 32 CPU par GPU
  jusqu'à 2 GPU, 12 par GPU à partir de 4). D'abord prévu sur 4 A100, mais seuls deux nœuds en ont autant (démarrage estimé à 22 h 50).
  L'INT4 pour l'entraînement ne ferait pas gagner de place (experts non compressibles par
  bitsandbytes). Logits calculés sur la réponse seulement (sinon ~2,5 Go de plus sur le GPU 1).
- Premier test (job 12686879, 17/12 au soir) : manque de mémoire au chargement, la table Engram
  (38 Gio d'un bloc) partait sur le GPU 0. Cause : `ple_layer_ids = [2]` compte les couches à
  partir de 1 (l'Engram est sur la couche d'indice 1), notre règle « Engram en RAM » visait la
  couche d'indice 2.
- Deuxième test (job 12705278, 18/12 midi) : la bonne couche était visée, mais plantage
  « weight is on the meta device ». Pour accelerate, placer un poids sur "cpu" veut dire
  « stocké en RAM, calculé sur GPU » : il le remplace par une coquille vide, que le bloc parent
  (sur GPU) essaie ensuite de copier. Solution reprise de transformers (`_no_placement_params`
  de Qwen4) : l'Engram n'apparaît pas dans la répartition, les autres poids de sa couche sont
  placés un par un ; la couche envoie elle-même les numéros de mots à la table en RAM. Les noms
  sont lus sur un squelette du modèle (device "meta"), plus de numéro de couche écrit à la main.
- Troisième test (job 12709310, 18/12 après-midi) : chargement OK (GPU 0 : 32,7 Gio, GPU 1 :
  32,6 Gio ; 35 G de paramètres sur GPU sur 56 G, le reste = Engram + vision en RAM), 11,3 M
  paramètres entraînés (0,02 %), entraînement + fusion (100 matrices) + conversion GGUF OK.
  Échec à la toute fin : `module purge` garde `spack/system`, les modules de llama.cpp
  (arborescence `cesga/2020`) ne se chargeaient plus. Corrigé (`module load cesga/2020 ...`).
- Vrai run sur 1 000 exemples (job 12712888, 1 h 08 en tout ; entraînement 26 min, 1,6 s par
  exemple : l'estimation de 5 s comptait le chargement). Limite de temps 3 h au lieu de 4 :
  Slurm le casait le jour même au lieu du 20/12.
- Perte (moyenne sur 16 questions) : 0,35 (pas 10) ; 0,14 ; 0,19 ; 0,36 ; 0,35 ; 0,21 (pas 60).
  Bruitée et partie basse : Qwen4 savait déjà faire la tâche.
- **Mesure (job 12715275)** : F1 69,8 → **81,6**, EM 49,2 → **74,9**, réponses de 7,8 à 2,7 mots,
  bout en bout 349 → 291 ms. Gain de format (extrait exact au lieu d'une phrase) ; 65 questions
  mieux, 11 moins bien. Revers : F1 nul de 20 à 27, le modèle n'écrit plus « le contexte ne le
  dit pas » quand la recherche a raté et invente un extrait (SQuAD n'a pas de question sans
  réponse). Détail dans le README, Phase 3.
- **3 configs sur le modèle fine-tuné (19/12, jobs 12732044-46)** : pro-TTFT 163 ms / 10,6 ms /
  204 ms / F1 82,7 ; pro-TPOT 271 / 8,9 / 302 / 81,6 ; mid 162 / 7,9 / **197** / **82,7**. +12 à
  +13 F1 partout ; mid gagne sur tous les critères. MTP moins efficace (66 % d'acceptation,
  réponses de ~5 tokens, couche MTP non fine-tunée).
- **Greffes** : `q/k/v/o_proj` (10 blocs classiques) et `in_proj_qkv/out_proj` (30 blocs
  linéaires) ; experts, routeur, Engram et MTP gelés. r = 16, alpha = 32, lr 2e-4, batch effectif
  16, 1 époque sur 1 000 exemples SQuAD train, perte sur la réponse seulement.
- **Fusion** directement dans les safetensors (W + (alpha/r)·B·A, seuls les fichiers touchés sont
  réécrits) : la couche MTP et les noms de tenseurs restent intacts pour le convertisseur GGUF de
  llama.cpp, qui gère Qwen4 (`conversion/qwen4exp.py`).
- Toute la chaîne tourne dans un job sur le disque local du nœud (téléchargement 5 min 30).

## 16 décembre 2026

### Phase 2, Qwen4 sur llama.cpp : recherche des trois configs (session A)

Méthode (README, « Phase 2 ») : pipeline seul, 1 utilisateur, 195 questions ; référence
remesurée dans la même série ; un réglage à la fois (série 1), puis combinaisons (séries 2
et 3) ; choix par `python -m rag.configs results/configs_qwen4.jsonl --ref llamacpp-qwen4-ref`
(F1 au plus 3 points sous la référence). Lanceur : `slurm/run_qwen4_configs.sh 1|2|3`.
Toujours `--cache-ram 0 --lazy-mode off` (table Engram en RAM). Les écarts entre deux
mesures d'une même config sont de l'ordre de **±6 à 8 ms** sur le TTFT (référence : 252 puis
258 ms) : en dessous, ne pas conclure.

| Config | TTFT perçu p50 | TPOT p50 | Bout en bout p50 | F1 |
|---|---|---|---|---|
| **référence** (3 passages, 64 requêtes en parallèle) | 258 ms | 10,4 ms | 340 ms | 68,2 |
| k = 1 (sans reranker) | 145 (−113) | 10,2 | 242 | 60,5 : **hors garde-fou** |
| k = 5 | 360 (+102) | 10,5 | 505 | 66,4 |
| reranker MiniLM, 20 candidats → 1 passage | 166 (−92) | 10,4 | 247 | **69,5** |
| MTP, 2 tokens d'avance | 263 (+5) | 7,8 (−25 %) | 325 | 68,0 |
| MTP, 3 tokens d'avance | 265 (+7) | **7,2** (−31 %) | 331 | 68,6 |
| lot de prefill 1024 (`--ubatch-size`, défaut 512) | 214 (−43) | 10,4 | 294 | 68,4 |
| 1 requête servie à la fois (`PARALLEL=1`) | 228 (−30) | 10,3 | 312 | 67,4 |
| flash attention coupée (défaut : auto, donc active) | 341 (+84) | 13,0 (+25 %) | 454 | 68,7 |
| KV cache en 8 bits | 261 (+3) | 10,6 | 340 | 68,5 |
| reranker → 1 + 1 requête à la fois | 162 | 10,3 | 244 | 69,5 |
| reranker → 1 + lot 1024 | **152** | 10,4 | 233 | 69,5 |
| reranker → 1 + MTP 2 | 162 | 7,7 | 221 | 69,3 |
| reranker → 1 + MTP 2 + 1 requête à la fois | 160 | 7,4 | **216** | 69,3 |
| reranker → 1 + MTP 2 + 1 requête + lot 1024 | 168 | 7,5 | 226 | 69,3 |
| MTP 2 + 1 requête à la fois | 237 | 7,3 | 300 | 67,2 |

(`lot 2048` : mémoire GPU insuffisante, 13 Go de tampons de calcul en plus des 31,5 Go
du modèle.)

Ce qu'on en retient :
- **Le reranker est le levier TTFT de Qwen4** : son prefill coûte cher (~250 ms pour 3
  passages, contre ~100 ms pour Qwen3.5 sur vLLM). Trier 20 candidats (14 ms) pour n'envoyer
  qu'un passage fait gagner ~90 ms, et le F1 monte un peu (69,5 contre 68,2) : le passage
  envoyé est plus souvent le bon (Recall@1 0,85 contre 0,71 pour FAISS seul). Sans reranker,
  k = 1 perd 8 points de F1.
- **Le MTP est le levier TPOT** : la couche de prédiction multi-token de Qwen4 (déjà dans le
  GGUF unsloth) fait baisser le TPOT de 25 à 31 % sans toucher au TTFT ni à la qualité.
- **Les deux se cumulent** : TTFT perçu −98 ms, TPOT −30 %, bout en bout −124 ms (340 → 216).
- La flash attention (active par défaut) vaut ~25 % sur les deux métriques.
- Lot de prefill 1024 : −43 ms avec 3 passages (~560 tokens, un lot au lieu de deux). Avec 1
  passage, le prompt tient déjà dans 512 : les écarts restants (152 à 168 ms) sont dans le bruit.
- 1 requête à la fois : −30 ms à 1 utilisateur, mais ce réglage ne sert pas plusieurs
  utilisateurs ; KV 8 bits et k = 5 n'apportent rien.
- **À 1 utilisateur, la combinaison reranker + MTP gagne sur les trois critères** : pas de
  vrai compromis TTFT / TPOT. Les configs se distinguent sous charge (1 requête à la fois et
  MTP coûtent du débit) : test de charge des configs retenues à faire.

Configs proposées (règle de `rag.configs`, ajustée par le bruit de mesure et la charge) :
- **pro-TTFT** : reranker → 1 passage + lot 1024 (`rr20-k1-ub1024`) : 152 ms, F1 69,5 ;
- **pro-TPOT** : MTP 3 tokens, 3 passages (`mtp3`) : 7,2 ms, F1 68,6 ;
- **mid** : reranker → 1 passage + MTP 2, plusieurs requêtes en parallèle (`rr20-k1-mtp2`) :
  162 ms, 7,7 ms, 221 ms ; dans le bruit de la meilleure (`...-np1`, 216 ms), et capable de
  servir plusieurs utilisateurs.

**Test de charge des 3 configs** (`./slurm/run_qwen4_configs.sh 4`, jobs 12665284-86 ;
`results/bench/llamacpp-qwen4-cfg-*`). Médiane de 3 runs par palier. Prompts du test :
300 tokens pour les configs avec reranker (1 passage), 700 sinon. Nouvelle mesure du
pipeline au passage : 153 / 272 / 161 ms de TTFT perçu (contre 152 / 265 / 162) :
reproductible à ~7 ms près.

| Utilisateurs | Référence (700 tokens) | pro-TTFT : reranker + lot 1024 (300) | pro-TPOT : MTP 3 (700) | mid : reranker + MTP 2 (300) |
|---|---|---|---|---|
| 1 | 73 tok/s · TPOT 9,6 · TTFT 257 | 87 · 9,5 · **129** | 77 · **8,5** · 267 | 88 · 9,3 · 138 |
| 4 | 133 · 16,0 · 927 | **185** · 15,4 · 402 | 99 · 31,0 · 409 | 143 · 23,0 · 236 |
| 16 | 172 · 67,9 · 1 570 | **282** · **44,6** · 803 | 116 · 116 · 969 | 161 · 88 · 468 |
| 32 | 180 · 149 · 1 822 | **308** · 86 · 1 116 | 111 · 250 · 1 863 | 150 · 191 · 884 |
| 64 | 188 · 310 · 2 001 | **327** · 175 · 1 277 | 96 · 566 · 3 937 | 131 · 450 · 1 788 |

(débit en tokens générés par seconde · TPOT p50 en ms · TTFT p50 en ms)

- **Le MTP s'effondre sous charge** : avec MTP 3, le débit *baisse* quand on ajoute des
  utilisateurs (116 → 96 tok/s de 16 à 64) et le TPOT explose (566 ms à 64). Avec plusieurs
  requêtes, le GPU est déjà occupé : les tokens devinés puis refusés sont du calcul perdu,
  et llama.cpp vérifie les brouillons requête par requête. Même tendance que sur Qwen3.5
  (lot B2), en bien plus marqué. Limite : les prompts du test sont aléatoires, le MTP y
  devine moins bien que sur de vraies réponses RAG ; son coût est surestimé, mais l'écart
  est trop grand pour changer la conclusion.
- **pro-TTFT est la meilleure config dès 4 utilisateurs** : débit +74 % face à la
  référence à 64 utilisateurs (327 contre 188 tok/s), TTFT divisé par 1,6 à 2,3. Une partie
  du gain vient des prompts plus courts (le reranker n'envoie qu'un passage) : c'est bien
  l'effet attendu du reranker sous charge, mais le test ne sépare pas ce gain de celui du
  lot de prefill 1024.
- **Besoin du projet** (TTFT p95 < 1 s, TPOT p95 < 50 ms) : Qwen4 sur llama.cpp le tient
  jusqu'à **~4 utilisateurs** avec pro-TTFT (TTFT p99 478 ms, TPOT 15 ms), pas à 16
  (TTFT p99 1,6 s). La référence ne le tient qu'à 1 utilisateur. Pour comparaison,
  Qwen3.5 sur vLLM tient le TPOT jusqu'à 32 utilisateurs.
- Conclusion : **à 1 utilisateur, mid (reranker + MTP) est la meilleure ; dès qu'il y a
  plusieurs utilisateurs, pro-TTFT (reranker, sans MTP)**. Le MTP est un réglage
  « mono-utilisateur ».

### Biais à corriger : 7B BF16 contre MoE INT4

L'avance du MoE en TPOT (6,9 contre 12,6 ms) mélange deux effets : moins de paramètres
actifs (~3 Md contre 7 Md) **et** une quantification plus forte (INT4 contre BF16). Octets
relus par token : ~4,4 Go (MoE INT4), ~14 Go (7B BF16), ~5 Go estimés pour un 7B INT4. À
quantification égale, l'écart de TPOT pourrait être faible, et l'avantage du MoE serait
surtout la qualité (F1 78 contre 74). Le lot B5 (7B INT4 / INT8 dans vLLM) tranche.

**Résultat du lot B5 (session B, `results/pipeline_quant7b.jsonl`, `results/bench/vllm-7b-int*`)** :

| 1 utilisateur (pipeline) | 7B BF16 | 7B INT8 (GPTQ) | 7B INT4 (AWQ) | MoE INT4 |
|---|---|---|---|---|
| TTFT p50 | 51 ms | 68 ms | 58 ms | 98 ms |
| TPOT p50 | 12,6 ms | 8,0 ms | **5,8 ms** | 6,9 ms |
| F1 | 73,9 | 74,1 | 72,6 | **78,4** |
| Débit 16 / 64 utilisateurs (bench) | 609 / 920 tok/s | 594 / 724 | 692 / 802 | 634 / 846 |

Hypothèse confirmée : **à quantification égale (INT4), le 7B dense écrit plus vite que le
MoE** (5,8 contre 6,9 ms) et sort son premier mot plus tôt (58 contre 98 ms). L'avance du MoE
en TPOT venait donc de la quantification, pas de l'architecture. Ce que le MoE apporte
vraiment : **la qualité** (+6 points de F1 face au 7B INT4). Le MoE reste meilleur sous
forte charge (846 contre 802 tok/s à 64 utilisateurs). La quantification du 7B ne coûte
presque rien en qualité (F1 72,6 à 74,1) et n'aide pas le TTFT (prefill limité par le
calcul ; l'INT8 est même plus lent, 68 ms : déquantification).

Autre mesure liée (lot B1) : de 1 à 10 passages, le TPOT ne bouge que de 3 à 5 % (7B : 12,4 →
12,8 ms ; MoE : 6,9 → 7,2 ms) alors que le TTFT est multiplié par 5. Le KV cache du contexte
(~56 Ko par token pour le 7B, < 100 Mo) pèse moins de 1 % des octets relus à chaque token.

### Passage du prof

- Métrique de recherche : **Recall@k** (déjà mesurée : Recall@1/5/10 et MRR ; le lot top-k
  donne Recall@k en fonction de k).
- Objectif : **répondre vite au premier utilisateur**, donc le **TTFT** en priorité. Si on
  raisonne en speedup, c'est le RAG qui limite : coût fixe embedding + recherche (Amdahl)
  et prompt rallongé que le prefill doit traiter.
- Ajouter **Qwen4-35B-A3B** et expliquer dans le rapport **pourquoi il pèse si lourd**.

### Synthèse orientée TTFT (`python -m rag.ttft_table`)

TTFT perçu = embedding + recherche + reranker + TTFT du LLM (somme des médianes), A100
sauf mention, 1 utilisateur, 195 questions. Speedup sur le bout en bout p50 par rapport à
la baseline.

| Variante | TTFT perçu p50 | dont RAG | TTFT du LLM | Bout en bout p50 | Speedup | F1 |
|---|---|---|---|---|---|---|
| Baseline : Qwen2.5-7B, transformers | 62 ms | 9 ms (14 %) | 54 ms | 143 ms | 1,00× | 74,5 |
| Même 7B, vLLM | 68 ms | 17 ms (24 %) | 51 ms | 118 ms | 1,21× | 73,9 |
| Même 7B, vLLM, 5 passages (k = 5) | 90 ms | 17 ms (19 %) | 74 ms | 144 ms | 1,00× | 77,4 |
| Même 7B INT8 (GPTQ), vLLM | 82 ms | 14 ms (17 %) | 68 ms | 116 ms | 1,24× | 74,1 |
| Même 7B INT4 (AWQ), vLLM | 70 ms | 12 ms (17 %) | 58 ms | 99 ms | 1,45× | 72,6 |
| Qwen3.5-9B, vLLM | 83 ms | 17 ms (21 %) | 65 ms | 196 ms | 0,73× | 63,5 |
| MoE 35B-A3B INT4, vLLM (k = 3) | 112 ms | 14 ms (12 %) | 98 ms | 133 ms | 1,07× | 78,5 |
| MoE, 1 seul passage (k = 1) | 69 ms | 14 ms (20 %) | 55 ms | 102 ms | 1,40× | 68,2 |
| MoE + speculative decoding MTP (3) | 123 ms | 14 ms (11 %) | 109 ms | 149 ms | 0,96× | 78,3 |
| MoE + reranker bge, 20 candidats | 131 ms | 34 ms (26 %) | 98 ms | 153 ms | 0,94× | 63,0 |
| MoE + reranker MiniLM, 20 candidats | 125 ms | 27 ms (22 %) | 98 ms | 148 ms | 0,97× | 81,2 |
| MoE + reranker MiniLM, 50 candidats | 143 ms | 43 ms (30 %) | 100 ms | 169 ms | 0,85× | 83,9 |
| MoE + embedding bge-large | 120 ms | 19 ms (16 %) | 100 ms | 140 ms | 1,02× | 82,2 |
| MoE FP8 sur 2 GPU | 127 ms | 12 ms (10 %) | 115 ms | 147 ms | 0,97× | 78,3 |
| MoE, SGLang | 259 ms | 10 ms (4 %) | 249 ms | 294 ms | 0,49× | 78,8 |
| MoE Q4_K_M, llama.cpp | 215 ms | 10 ms (5 %) | 206 ms | 257 ms | 0,56× | 78,8 |
| Qwen4, llama.cpp, table en RAM | 252 ms | 10 ms (4 %) | 242 ms | 333 ms | 0,43× | 68,2 |
| Qwen3.5-27B INT4, vLLM | 228 ms | 19 ms (9 %) | 209 ms | 398 ms | 0,36× | 75,6 |
| Qwen3.5-9B Q4_K_M, llama.cpp, T4 | 617 ms | 9 ms (2 %) | 608 ms | 928 ms | 0,15× | 60,1 |

Ce qu'on en retient (réponse à la remarque du prof sur le speedup) :
- **Pour le premier mot, la baseline est déjà la meilleure** (62 ms perçus). Le prefill est
  limité par le calcul et transformers fait déjà de bons GEMM cuBLAS : vLLM n'y gagne rien
  (54 → 51 ms). vLLM accélère le décodage (22,2 → 12,6 ms par token), pas le premier token.
- **Le speedup de bout en bout plafonne à 1,2–1,4×** : les réponses SQuAD font ~13 tokens,
  donc le TTFT pèse lourd dans le total, et le coût fixe du RAG (9 à 17 ms d'embedding +
  recherche) ne bouge pas (loi d'Amdahl). Seul levier qui réduit nettement le TTFT :
  donner moins de passages (k = 1 : 55 ms), au prix de 10 points de F1.
- **Le MoE achète la qualité (+4 points de F1) avec du TTFT** : 98 ms contre 51, à cause de
  son prefill peu efficace (13 % du pic, voir le profilage) et de ~40 ms hors GPU.
- Speculative decoding, reranker et 2 GPU allongent le TTFT : ils servent la génération, la
  qualité ou la mémoire, pas le premier mot.
- L'embedding est plus lent quand il partage le GPU avec vLLM (13 à 19 ms) qu'à côté de
  llama.cpp ou SGLang (9 à 10 ms) ou seul (8,7 ms) : les deux se disputent le GPU.
- **Lots B3 et B4 : la qualité s'achète en ms avant le premier mot, et pas cher.** Reranker
  MiniLM sur 20 candidats : F1 78,5 → 81,2 pour +13 ms ; sur 50 : 83,9 pour +29 ms.
  Embedding bge-large au lieu de bge-small : F1 82,2 pour +5 ms (Recall@3 0,87 → 0,90 ;
  bge-base, curieusement, fait moins bien : 0,85). Ces leviers gardent 3 passages : le TTFT
  du LLM ne change pas, seul le coût du RAG augmente.
- **Lot B5 : le 7B INT4 est la variante la plus rapide de bout en bout** (99 ms, 1,45×,
  TPOT 5,8 ms) pour un F1 de 72,6.
- Choix selon le besoin : TTFT minimal → 7B dense (INT4 sur vLLM pour aussi le TPOT) ;
  qualité à TTFT raisonnable (~110-125 ms) → MoE INT4 sur vLLM, k = 3, avec bge-large ou un
  reranker MiniLM (F1 81 à 84).

### Qwen4-35B-A3B : pourquoi 57B paramètres pour un « 35B »

Lu dans `config.json` et `model.safetensors.index.json` (Qwen/Qwen4-35B-A3B) :
- 56,8B paramètres (113,7 Go en BF16), contre 35B pour Qwen3.5-35B-A3B. L'écart vient
  d'une **mémoire de n-grammes (« Engram »)** : `ngram_vocab_size_base = 10 000 000`,
  `ple_embed_dim = 2048`, dans la couche 2 (`ple_layer_ids = [2]`), découpée en 128 shards.
  10 M × 2 048 ≈ **20,5B paramètres**.
- Principe : pour chaque groupe de 3 tokens (`ngram_size = 3`), le modèle **lit quelques
  lignes** de cette table (8 têtes par n-gramme) au lieu de calculer. Énormément de
  mémoire, très peu de calcul et d'octets lus par token : de la connaissance stockée en
  table de consultation. Accès très clairsemé, donc la table peut vivre en RAM CPU
  (unsloth l'annonce même sur SSD).
- Autres nouveautés : attention clairsemée avec « indexer » (budget 2 048 tokens),
  hyper-connexions, couche MTP (plusieurs tokens prédits à la fois), attention linéaire
  sur 3 couches sur 4 comme Qwen3.5.
- Exécution : ni vLLM 0.19.1 ni transformers 5.20 ne connaissent `qwen4_moe` (il faut
  transformers 5.26 et des versions de vLLM/SGLang compilées pour CUDA 13, impossibles sur
  FT3). llama.cpp (compilé le 15/12) le gère : GGUF unsloth UD-Q4_K_M = 23,7 Go de modèle
  + 11,5 Go de table Engram.
- Expérience prévue au départ : table Engram **sur GPU** puis **en RAM CPU**. Abandonnée :
  les deux variantes occupaient la même mémoire GPU (31,5 Go). Dans le code de llama.cpp,
  les tenseurs de la couche d'entrée (`LLM_TENSOR_LAYER_INPUT`, dont `per_layer_token_embd`,
  c.-à-d. la table Engram) sont **toujours côté CPU** (`dev_input = cpu_dev`), comme la
  table d'embeddings ; le GPU ne reçoit que les lignes lues à chaque token. La variante
  « GPU » a été annulée. Tout mettre sur le GPU ne tiendrait pas de toute façon (35 Go de
  poids + cache KV sur 40 Go).
- **Ce qui compte vraiment : où vit la table côté CPU.** Par défaut (`--lazy-mode auto`),
  llama.cpp ne garde pas en mémoire les tables de plus de 4 Gio : il en lit les lignes
  **sur disque à la demande** (ici `$STORE`, stockage réseau). `--lazy-mode off` la charge
  entièrement en RAM. Même GGUF, même GPU, mêmes réponses (EM/F1 identiques) :

| Qwen4 UD-Q4_K_M, llama.cpp, A100 | Engram sur disque | Engram en RAM | Qwen3.5-35B-A3B Q4_K_M |
|---|---|---|---|
| TTFT pipeline p50 / p95 | 899 / 1 695 ms | **242 / 316 ms** | 206 / 265 ms |
| TPOT pipeline p50 | 25,7 ms | **10,4 ms** | 7,6 ms |
| Bout en bout p50 / p95 | 1 168 / 2 237 ms | 333 / 567 ms | 257 / 375 ms |
| Débit, 1 / 64 utilisateurs | 49 / 158 tok/s | 73 / 188 tok/s | 98 / 218 tok/s |
| EM / F1 | 47,2 / 68,2 | 47,2 / 68,2 | 68,7 / 78,8 |

  - Sur disque, la latence **baisse au fil du run** (TTFT à 1 utilisateur : 1 173, puis
    313, puis 280 ms d'un run à l'autre) : le cache de pages du système se remplit peu à
    peu avec les lignes déjà lues. Le pipeline, passé en premier, en paie le prix fort.
  - En RAM : **TTFT 3,7× plus court, TPOT 2,5× plus court**. Réponse à la question du prof :
    Qwen4 « pèse » 57B paramètres, mais 20,5B sont une table qu'on consulte (quelques
    lignes par token) au lieu de la calculer. Elle n'a pas besoin d'être sur le GPU, il
    suffit qu'elle soit en RAM : 11,5 Go de RAM CPU, 0 Go de GPU en plus.
  - Face à Qwen3.5 sur le même moteur : +18 % de TTFT, +37 % de TPOT (consultation de la
    table, transfert CPU → GPU des lignes lues, attention clairsemée), et un débit sous
    charge un peu plus bas (188 contre 218 tok/s).
  - F1 plus bas que Qwen3.5 (68,2 contre 78,8) à cause du style : Qwen4 répond en phrases
    complètes (« The British East India Company was established in 1599. » pour « 1599 »),
    ce que EM/F1 pénalisent. Sur un échantillon vérifié à la main, les réponses sont justes.
  - Tag `llamacpp-qwen4-q4km-engram-cpu` = run « sur disque » (nom donné avant de
    découvrir le mode lazy) ; `llamacpp-qwen4-q4km-engram-ram` = run en RAM.

### Lot B1 (session B) : nombre de passages k (`results/pipeline_topk_prefix.jsonl`)

MoE INT4 sur vLLM, 1 utilisateur, 195 questions (moyenne des runs « on » et « off », voir
plus bas pourquoi ils sont équivalents) :

| k | Recall@k | Tokens de prompt | TTFT p50 | Bout en bout p50 | F1 |
|---|---|---|---|---|---|
| 1 | 0,713 | 222 | 55 ms | 102 ms | 68,3 |
| 3 | 0,872 | 566 | 98 ms | 135 ms | 78,4 |
| 5 | 0,908 | 909 | 99 ms | 144 ms | 79,6 |
| 10 | 0,923 | 1 756 | 126 ms | 180 ms | 79,6 |

- C'est le compromis du prof en chiffres : plus de passages = meilleur Recall@k, mais prompt
  plus long, donc TTFT plus long. Au-delà de k = 3 à 5 le F1 ne bouge plus (le bon passage
  est déjà là 87 à 91 % du temps) alors que le TTFT continue de monter. **k = 3 reste le
  bon choix pour le TTFT** ; k = 5 gagne +1 point de F1 pour +9 ms de bout en bout.
- TTFT presque identique à k = 3 et k = 5 (566 contre 909 tokens) : en dessous de ~1 000
  tokens, le prefill du MoE est dominé par le coût fixe (lecture de presque tous les experts,
  surcoût hors GPU de ~40 ms, voir le profilage), pas par le nombre de tokens.
- **Cache de préfixe : comparaison non valable.** Dans les deux runs, le log vLLM indique
  `enable_prefix_caching=False` et 0 % de hits : vLLM 0.19.1 désactive ce cache pour les
  modèles hybrides (attention linéaire) comme Qwen3.5, quelle que soit l'option. Pour
  mesurer le cache de préfixe, il faudrait un modèle à attention classique (Qwen2.5-7B).

**Repris en session A sur Qwen2.5-7B** (vLLM, cache bien actif cette fois :
`enable_prefix_caching=True` contre `False` dans les logs) :

| k | Tokens de prompt | TTFT p50, cache activé | TTFT p50, désactivé | Bout en bout p50 (activé) | F1 |
|---|---|---|---|---|---|
| 1 | 217 | 26,8 ms | 27,9 ms | 92 ms | 64,7 |
| 3 | 560 | 51,1 ms | 52,0 ms | 116 ms | 73,8 |
| 5 | 902 | 71,5 ms | 73,5 ms | 140 ms | 77,6 |
| 10 | 1 748 | 137,5 ms | 141,1 ms | 212 ms | 77,0 |

- **Cache de préfixe : gain de 1 à 4 ms seulement (2 à 3 %).** Taux de réutilisation dans
  les logs : 1 à 3 %. Dans un RAG, seule la consigne système est commune à toutes les
  questions ; les passages changent à chaque question. Le cache servirait pour une
  conversation à plusieurs tours, ou un long document commun, pas pour notre scénario.
- Le TTFT du 7B croît **proportionnellement** au prompt (27 → 51 → 72 → 138 ms), alors
  que celui du MoE reste presque plat jusqu'à ~900 tokens (55 → 98 → 99 ms) : le coût du
  MoE est surtout fixe (lecture des experts, surcoût hors GPU).
- Sur le 7B, **k = 5 est un bon point** : F1 77,6 (proche du MoE à k = 3 : 78,4) pour un
  TTFT de 72 ms (contre 98 ms pour le MoE). TTFT perçu ≈ 16 + 72 = 88 ms.
- Comme pour le MoE, au-delà de k = 5 le F1 ne monte plus et le TTFT double.

### Lot B3 (session B) : reranker (`results/pipeline_rerank.jsonl`)

1er run avec **bge-reranker-base** (MoE INT4 sur vLLM, top 3 gardés parmi N candidats) :

| N candidats | Recall@3 | Temps du reranker p50 | Bout en bout p50 | F1 |
|---|---|---|---|---|
| 0 (sans) | 0,872 | 0 | 133 ms | 78,4 |
| 10 | 0,692 | 13 ms | 147 ms | 67,0 |
| 20 | 0,672 | 20 ms | 153 ms | 63,0 |
| 50 | 0,646 | 49 ms | 190 ms | 60,6 |

Résultat anormal : le reranker **dégrade** la recherche. Vérifications (job de test, 200
questions, mêmes 20 candidats FAISS) :
- notre code n'y est pour rien : bge-reranker-base appelé directement avec transformers
  (méthode de sa fiche) donne le même Recall@3 de 0,675 ; FP16 et FP32 identiques ;
- face à des passages tirés au hasard il trouve le bon dans 98,5 % des cas : il ne
  distingue mal que des passages proches (souvent le même article Wikipédia) ;
- exemple : « What is a common occurrence during summer days? », il note 0,97 un
  paragraphe sur un festival de la Saint-Jean à Varsovie et 0,01 le bon (orages d'été) ;
- un autre reranker, **ms-marco-MiniLM-L6-v2**, donne **0,91** contre 0,87 pour FAISS seul.

Cause exacte non trouvée (modèle peu adapté à SQuAD, ou chargement incorrect par
transformers 5.20). Le reranker par défaut est maintenant ms-marco-MiniLM-L6-v2 (22M
paramètres, aussi plus rapide) ; relance à faire par la session B (`./slurm/run_rerank.sh`,
tags `vllm-moe-int4-rerank*-minilm`). Leçon : un modèle « connu » se vérifie sur ses
propres données avant d'être mis dans la chaîne.

**Reranker Qwen (demande du prof), test rapide session A** (job 12662470, log
`logs/rerank_test_qwen_12662470.out`). 200 questions, mêmes 20 candidats FAISS, GPU A100,
FP16, chargés par `rag/reranker.py` (CrossEncoder). Temps = reclasser 20 candidats, p50.

| Reranker | Taille | Recall@1 | Recall@3 | Temps p50 |
|---|---|---|---|---|
| FAISS seul | – | 0,710 | 0,870 | 0 |
| ms-marco-MiniLM-L6-v2 | 22M | 0,850 | 0,915 | **16 ms** |
| Qwen3-Reranker-0.6B | 0,6 Md | 0,850 | 0,930 | 124 ms |
| Qwen3-Reranker-4B | 4 Md | **0,880** | **0,935** | 495 ms |

(Le bon passage est dans le top-20 FAISS pour 94 % des questions : plafond de tout reranker.)

Lecture orientée TTFT : avec un bon reranker, on peut n'envoyer **qu'un passage** (Recall@1
0,85, proche du Recall@3 de FAISS seul, 0,87). Passer de 3 passages à 1 fait gagner 25 à
40 ms de prefill (lot B1). MiniLM coûte 16 ms : **rentable**. Qwen3-0.6B coûte 124 ms pour le
même Recall@1 : **plus cher que le gain**. Qwen3-4B est le meilleur en qualité mais coûte
une demi-seconde. Conclusion : les rerankers Qwen sont les plus précis, mais trop lourds pour
le TTFT ; pour « répondre vite », le petit cross-encoder gagne. À confirmer dans le pipeline
complet (MoE, `TOPK=1`, mesure du TTFT perçu et du F1).

### Lot B2 (session B) : speculative decoding MTP (`results/pipeline_spec.jsonl`)

Qwen3.5 embarque une tête MTP qui propose 1 ou 3 tokens d'avance ; le modèle les vérifie
en une seule passe. MoE INT4 sur vLLM :

| | sans MTP | MTP, 1 token | MTP, 3 tokens |
|---|---|---|---|
| Pipeline RAG : TTFT p50 | 98 ms | 105 ms | 109 ms |
| Pipeline RAG : TPOT p50 | 6,9 ms | 5,9 ms | **4,5 ms** |
| Pipeline RAG : bout en bout p50 / p95 | 133 / 267 ms | 142 / 255 ms | 149 / 217 ms |
| Pipeline RAG : EM / F1 | 68,7 / 78,5 | 68,2 / 78,5 | 68,2 / 78,3 |
| Taux d'acceptation (texte RAG) | | 94 à 97 % | 87 à 93 % |
| Test de charge (tokens aléatoires), 1 utilisateur : TPOT | 7,5 ms | 7,9 ms | 8,2 ms |
| Test de charge, 64 utilisateurs : débit | 846 tok/s | 750 tok/s | 590 tok/s |
| Taux d'acceptation (tokens aléatoires) | | 10 à 49 % | 20 à 54 % |

- Sur du vrai RAG, **le décodage est 35 % plus rapide avec 3 tokens** (6,9 → 4,5 ms),
  qualité inchangée (la vérification garantit la même sortie qu'en glouton). Les réponses
  recopient le contexte, donc elles sont très prévisibles : presque tout est accepté.
- Coût : la tête MTP ajoute ~10 ms au TTFT. Avec des réponses courtes (~13 tokens), le
  gain de bout en bout est nul à la médiane (149 contre 133 ms) mais réel sur la traîne
  (p95 217 contre 267 ms : les longues réponses en profitent).
- **Le test de charge de `vllm bench` ne convient pas pour mesurer cette technique** : ses
  prompts sont des tokens aléatoires, imprévisibles, donc la plupart des tokens proposés
  sont rejetés et le travail de vérification est perdu (débit −30 % à 64 utilisateurs).
  Sous forte charge, le GPU est déjà occupé par le batching : le speculative decoding
  sert surtout à faible charge.
- Pour l'objectif du prof (répondre vite au premier utilisateur) : MTP aide la vitesse de
  génération, pas le premier token.

### Profilage vLLM : où va le temps GPU (`results/profiling/`, `python -m rag.roofline`)

Profileur PyTorch de vLLM, `--enforce-eager`, 5 vraies requêtes RAG (~500 tokens de prompt)
pour le prefill puis 5 × 128 tokens pour le décodage, 1 utilisateur. Biais trouvé et
corrigé : l'échauffement réutilisait les questions profilées, le cache de préfixe sautait
une partie du prefill du 7B (52 % de hits, 190,9 au lieu de 242,9 ms ; archivé dans
`biased_prefix_cache_7b.jsonl`). Le MoE et le 9B (hybrides) n'ont pas ce cache dans vLLM.

| Modèle | Prefill (ms/req) | TFLOPS (% du pic) | Décodage (ms/token, eager) | Débit mémoire |
|---|---|---|---|---|
| Qwen2.5-7B BF16 | 48,6 | 134 (43 %) | 12,5 | 1,13 To/s (73 %) |
| Qwen3.5-9B BF16 | 62,9 | 110 (35 %) | 16,3 | 0,97 To/s |
| Qwen3.5-35B-A3B INT4 | 62,0 | 39 (13 %) | 12,5 (6,9 en service) | 0,35 To/s |

Répartition (familles de noyaux, `rag/kernels.py`) :
- 7B et 9B : 80 à 90 % en GEMM cuBLAS, dans les deux phases. Le prefill est limité par le
  calcul (intensité ~450 FLOP/octet, au-delà du point d'équilibre de 201), le décodage par
  la bande passante (intensité ~1 FLOP/octet).
- MoE, prefill : 47 % dans les experts (noyau Marlin INT4), 26 % en GEMM denses, 11 % en
  attention linéaire. Avec ~500 tokens × 8 experts parmi 256, chaque expert ne traite
  qu'environ 16 tokens : petites multiplications, déquantification INT4, et presque tous
  les experts sont lus (≈ 21 Go). Intensité ~117 FLOP/octet, sous le point d'équilibre, et
  seulement 13 % du pic : **c'est pourquoi le prefill du MoE n'est pas plus rapide que celui
  d'un dense de 7 à 9B malgré 3B paramètres actifs.**
- TTFT en service comparé au temps des noyaux : 7B 51 ms pour 48,6 ms de noyaux, 9B 66 pour
  62,9, mais **MoE 100 pour 62**. Le MoE perd donc en plus ~40 ms hors du GPU (CPU entre
  les noyaux, ordonnancement, état de l'attention linéaire) : à creuser avec Nsight Systems
  si le temps le permet.
- MoE, décodage : seulement ~4,4 Go lus par token, mais 12 % en copies et 10 % en
  normalisations non fusionnées en mode eager : énormément de petits noyaux. En service
  normal (CUDA graphs + torch.compile), le TPOT tombe à 6,9 ms ; le MoE reste loin de la
  bande passante, il est limité par le nombre de noyaux et la latence de lancement.

Figure : `results/profiling/roofline.png`.

**Nsight Systems, abandonné.** But : voir sur une frise où partent les ~40 ms hors GPU du
MoE (`slurm/nsys_vllm.slurm`, `rag/gpu_gaps.py`). Deux essais (jobs 12661994-5 puis
12662310-1, MoE et 7B) : sous `nsys launch`, le serveur vLLM se fige au démarrage
(processus endormi, 0 % CPU, GPU vide, aucun log pendant 30 min). Le 2e essai gardait le
moteur dans le processus du serveur (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) : même blocage.
Arrêté à 4 jours du rendu. Ce qui reste établi : 62 ms de noyaux GPU (profileur PyTorch)
pour 100 ms de TTFT servi. Pistes non testées : `nsys profile` sans traçage NVTX ni des
CUDA graphs, ou le serveur lancé avec `--enforce-eager`.

## 15 décembre 2026

### Cadrage

- Sujet choisi : système LLM + RAG. Scénario visé : **assistant de questions-réponses
  interactif, plusieurs utilisateurs simultanés**.
- Cibles : TTFT p95 < 1 s, TPOT p95 < 50 ms, montée en charge de 1 à 64 utilisateurs,
  qualité (Recall@k, EM, F1) au moins égale à la baseline.
- Jeu d'évaluation : SQuAD v1.1 (vérité terrain pour la recherche et pour la réponse).
- RAG « naïf » écrit à la main (pas de LangChain/LlamaIndex) pour chronométrer chaque étape.

### Choix des modèles

- Principal : **Qwen3.5-35B-A3B** (MoE). Intéressant côté GPU : en mémoire c'est un 35B
  (72 Go en BF16, ne tient pas sur une A100), mais un token décodé ne lit que ~3B de
  paramètres. Versions officielles GPTQ-Int4 et FP8, licence Apache 2.0.
- Qwen4-35B-A3B (sorti le 3/12/2026) écarté : 57B de paramètres dans les fichiers, pas
  d'INT4 officiel, prise en charge par les moteurs incertaine.
- Référence dense : d'abord Qwen2.5-7B. **Faiblesse identifiée** : génération différente,
  donc l'écart de qualité peut venir du modèle plus récent et pas de l'architecture MoE.
  Ajout de **Qwen3.5-9B** et **Qwen3.5-27B-GPTQ-Int4** (même génération). Qwen2.5-7B
  reste utile pour isoler l'effet du moteur (transformers contre vLLM).

### Environnement FT3 : problèmes rencontrés

| Problème | Cause | Solution |
|---|---|---|
| Dernier vLLM inutilisable | driver 570 = CUDA ≤ 12.8, vLLM ≥ 0.20 compilé pour CUDA 13 | `vllm==0.19.1` (torch 2.10 cu128) ; SGLang `0.5.10` (torch 2.9.1 cu128) |
| Module vLLM du cluster | version 0.12, trop ancienne pour Qwen3.5 | venv personnel |
| `sbatch` refusé | règle FT3 : 32 CPU par GPU | `--cpus-per-task=32` (64 pour 2 GPU) |
| HOME presque plein | quota 20 Go | caches pip / HF / vLLM / triton dans `$STORE` |
| vLLM plante au 2e job | cache de compilation pointant vers `/scratch/<jobid>` du job précédent | `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` dans `$STORE` |
| Résultats écrasés sur FT3 | la synchro `git archive` réécrivait `results/pipeline.jsonl` | synchro avec `--exclude=results --exclude=logs` ; 3 lignes récupérées depuis les logs |
| 27B INT4 : CUDA out of memory (2 fois) | 26,6 Gio de poids une fois chargé (pas ~15 Go), + encodeur d'images | le GPTQ officiel ne quantifie que les MLP (attention en BF16) ; `--language-model-only` + `GPU_UTIL=0.90` + `--max-num-seqs 64` (état de l'attention linéaire réservé par requête) |
| SGLang : `nvcc fatal: c++20` | SGLang compile des noyaux au démarrage, nvcc par défaut de FT3 = CUDA 11.2 | `module load cuda/12.8.0` dans le job |
| SGLang + MoE GPTQ : `moe_wna16_marlin_gemm` refuse BF16 | échelles GPTQ en FP16 | `--dtype float16` |
| SGLang en FP16 : plantage à la 1re requête (Triton, bf16/fp16) | état de convolution de l'attention linéaire en BF16 par défaut | `SGLANG_MAMBA_CONV_DTYPE=float16` (job 12639085) ; repli : SGLang sur le 9B BF16 (job 12639164) |
| Job SGLang « COMPLETED » mais résultats vides | le test de charge tournait contre un serveur mort | les jobs vérifient que le serveur vit avant le test de charge ; résultats vides dans `results/bench/failed/` |
| FAISS : job hors délai, CPU très lent à 1M | FAISS sur CPU sans nombre de threads fixé (probablement 1 seul cœur) | `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, nombre de threads enregistré, relance 100k/1M (job 12638913) |
| llama.cpp : pipeline RAG refusé (« exceeds the available context size ») | `-np 64 -c 65536` donne 1 024 tokens par requête, les prompts RAG vont jusqu'à ~1 300 | `--kv-unified` (cache partagé entre requêtes) |
| llama.cpp : TTFT de 1–2 s à 1 utilisateur, résultats incohérents en charge | cache de prompts en RAM : ~220 Mio copiés à chaque requête, 39 935 évictions dans un seul job | `--cache-ram 0` ; runs biaisés dans `results/bench/llamacpp_prompt_cache/` |
| FAISS IVF-PQ « GPU » aussi lent que le CPU à la construction | l'index était entraîné sur CPU puis copié sur GPU (30 min à 1M) | copie sur GPU avant l'entraînement (`rag/retriever.py`) |
| Partition T4 (`viz`) | 1 GPU et 2 jobs par utilisateur ; jobs T4 hors délai en 1 h | `--time=02:00:00` |

### Biais de mesure trouvés

1. **Pas d'échauffement** : premier test de charge du MoE, palier 16 utilisateurs à
   8,5 s de TTFT p99 et 398 tok/s. Avec échauffement : 868 ms et 634 tok/s. Ancien run
   gardé dans `results/bench/first_run_no_warmup/`.
2. **Même graine à chaque run** : `vllm bench` regénère les mêmes prompts aléatoires,
   déjà dans le cache de préfixe de vLLM. Le 7B semblait faire 1 410 tok/s à 64
   utilisateurs, en réalité 920. Runs biaisés dans `results/bench/same_seed/`.

### Résultats à 1 utilisateur (pipeline RAG, 195 questions)

| | 7B · transformers | 7B · vLLM | MoE INT4 · 1 GPU | MoE FP8 · 2 GPU |
|---|---|---|---|---|
| TTFT p50 | 54 ms | 51 ms | 100 ms | 115 ms |
| TPOT p50 | 22,2 ms | 12,6 ms | 6,9 ms | 6,2 ms |
| Bout en bout p50 / p95 | 143 / 486 ms | 117 / 293 ms | 134 / 287 ms | 147 / 276 ms |
| EM / F1 | 64,6 / 74,5 | 63,6 / 73,9 | 67,7 / 78,1 | 67,7 / 78,3 |
| Poids | 15 Go | 15 Go | 21 Go | 36 Go sur 2 GPU |

Recherche (bge-small + FAISS, ~2 000 paragraphes) : Recall@1 0,686, Recall@5 0,892,
Recall@10 0,938, MRR 0,775 ; embedding ~9 ms, recherche ~0,2 ms. Le LLM représente
plus de 90 % du temps.

### Montée en charge (médiane de 3 runs, tokens/s · TPOT p50)

| Utilisateurs | 7B BF16 · 1 GPU | MoE INT4 · 1 GPU | MoE FP8 · 2 GPU |
|---|---|---|---|
| 1 | 74 · 12,7 ms | 111 · 7,5 ms | 118 · 6,6 ms |
| 4 | 245 · 13,7 ms | 293 · 9,5 ms | 302 · 10,0 ms |
| 16 | 609 · 22,0 ms | 634 · 20,3 ms | 637 · 20,9 ms |
| 32 | 802 · 32,3 ms | 782 · 34,3 ms | 799 · 32,3 ms |
| 64 | 920 · 61,8 ms | 846 · 68,5 ms | 893 · 64,6 ms |

TTFT p99 pour les trois : ~870 ms à 16 utilisateurs, ~1,6 s à 32, ~3,3 s à 64.

### Qwen3.5-9B BF16 sur vLLM (référence dense, même génération que le MoE)

- 1 utilisateur : TTFT 66 ms, TPOT 13,9 ms, bout en bout 198 / 509 ms (p50 / p95).
- Qualité : **EM 40,5 / F1 63,1**, nettement sous le MoE (67,7 / 78,1) et même sous
  Qwen2.5-7B. L'EM très bas avec un F1 correct et un bout en bout long suggère des
  réponses en phrases complètes (souvent coupées à 32 tokens) plutôt que des erreurs :
  **Vérifié** (`results/answers/vllm-dense9b-bf16.jsonl`) : les réponses sont justes mais en
  phrases (« The British East India Company was established in 1599. » pour « 1599 »).
  Pas un bug : un style de réponse que l'EM pénalise. Le F1 est la métrique à comparer
  entre modèles ; l'EM n'est fiable qu'entre variantes d'un même modèle.
- Charge (médiane, tok/s · TPOT p50) : 1 → 67 · 13,9 ; 4 → 219 · 14,3 ; 16 → 519 · 24,6 ;
  32 → 656 · 40,0 ; 64 → 724 · 79,0. Moins bon que le MoE INT4 à tous les paliers
  (9B en BF16 = 18 Go lus par pas, contre ~2 Go d'experts actifs en INT4).
- Runs très stables (< 1 % d'écart).

### Qwen3.5-27B GPTQ-Int4 sur vLLM

- Le GPTQ officiel ne quantifie **que les couches MLP** : l'attention (pleine et linéaire),
  les embeddings et lm_head restent en BF16. Résultat : 26,6 Gio sur le GPU, plus que le
  MoE INT4 (21 Gio), et il ne reste que ~8 Go pour le cache KV.
- 1 utilisateur : TTFT 209 ms, TPOT 24,2 ms, bout en bout 398 / 804 ms. Lire ~26,6 Gio par
  token à 1,55 To/s prend au minimum ~18 ms : on est à ~75 % de la bande passante, donc
  c'est la taille des poids qui limite, comme prévu pour un modèle dense.
- Qualité : EM 58,5 / F1 75,6. Meilleur que le 9B mais **sous le MoE** (67,7 / 78,1).
- Charge : sature à ~200 tok/s dès 32 utilisateurs (TPOT 127 ms, TTFT p99 7,6 s), contre
  846 tok/s pour le MoE à 64. Peu de place pour le cache KV + prefill coûteux (27B actifs).
- Conclusion : à mémoire comparable, le MoE est **4× plus rapide en charge** et meilleur en
  qualité que le dense de même génération. C'est l'argument principal pour le MoE.

### SGLang 0.5.10 contre vLLM 0.19.1 (même client, mêmes graines)

MoE INT4 : SGLang calcule en FP16 (obligatoire, voir problèmes), vLLM en BF16.
9B : BF16 dans les deux moteurs, comparaison propre.

| Utilisateurs | MoE · vLLM | MoE · SGLang | 9B · vLLM | 9B · SGLang |
|---|---|---|---|---|
| 1 | 111 · 7,5 ms | 111 · 7,7 ms | 67 · 13,9 ms | 62 · 15,0 ms |
| 4 | 293 · 9,5 ms | 311 · 9,2 ms | 219 · 14,3 ms | 210 · 15,1 ms |
| 16 | 634 · 20,3 ms | 661 · 15,7 ms | 519 · 24,6 ms | 511 · 20,0 ms |
| 32 | 782 · 34,3 ms | 769 · 20,8 ms | 656 · 40,0 ms | 661 · 32,0 ms |
| 64 | **846** · 68,5 ms | 780 · **20,9 ms** | **724** · 79,0 ms | 617 · 47,4 ms |

(tokens/s · TPOT p50, médiane de 3 runs.) TTFT p50 à 64 utilisateurs : vLLM ~0,5–0,6 s,
SGLang 2,5 s (9B) et 4,3 s (MoE).

- À 1 utilisateur, les deux moteurs se valent.
- Jusqu'à 16 utilisateurs, SGLang fait un peu mieux (TPOT plus bas, débit égal ou +4 %).
- Au-delà, **politiques différentes** : SGLang garde un TPOT bas mais fait attendre les
  requêtes (TTFT qui explose), vLLM accepte tout le monde et laisse monter le TPOT.
  Dans le log SGLang du MoE, jamais plus de 25 requêtes en cours. Hypothèse : nombre de
  places réservées pour l'état de l'attention linéaire. À vérifier.
- Qualité identique (MoE : EM/F1 68,2 / 78,8 sur SGLang ; le FP16 ne dégrade rien).
- **À expliquer** : dans le pipeline RAG (endpoint chat, streaming), le TTFT SGLang est
  ~245 ms pour les deux modèles, contre 70–90 ms dans `vllm bench` (endpoint completions).
  Surcoût fixe ~170 ms côté endpoint chat de SGLang, pas côté GPU.

### FAISS, relance avec 32 threads (job 12638913, hors délai avant le dernier cas)

- Les chiffres CPU sont **inchangés** avec 32 threads OpenMP (Flat 1M : 123 ms par requête,
  25 requêtes/s en lot). Mon hypothèse « 1 seul thread » était fausse ; cause encore
  inconnue (BLAS du paquet faiss-gpu ?). Ne pas conclure sur le CPU en lot sans vérifier.
- IVF-PQ à 1M sur CPU : 0,74 ms par requête, Recall@1 0,548 (comme à 100k).
- Reste IVF-PQ à 1M sur GPU (le job a manqué de temps : construction de l'index longue).

### Choix du modèle d'embedding (FAISS Flat GPU, 1 000 questions)

| Modèle | Paramètres | Recall@1 | Recall@5 | MRR@10 | Embedding 1 requête A100 / T4 | Indexation corpus A100 / T4 | Mémoire |
|---|---|---|---|---|---|---|---|
| bge-small | 33M | 0,686 | 0,892 | 0,775 | 8,7 / 8,2 ms | 2,0 / 4,7 s | 0,6 Go |
| bge-base | 110M | 0,701 | 0,906 | 0,789 | 8,9 / 8,2 ms | 1,8 / 7,7 s | 1,3 Go |
| bge-large | 335M | 0,707 | 0,913 | 0,794 | 15,7 / 14,3 ms | 3,5 / 21,9 s | 2,1 Go |

- Qualité identique sur les deux GPU (même calcul FP16), comme attendu.
- **À 1 requête, l'embedding ne dépend ni du modèle (small/base) ni du GPU** : ~8 ms partout,
  le T4 est même un peu plus rapide. Le temps vient du lancement des noyaux et du CPU
  (tokenisation, Python), pas du calcul. Le GPU ne compte que pour l'indexation en lot :
  T4 2,3× (small) à 6× (large) plus lent que l'A100.
- Conséquence pour le choix : **bge-base apporte +1,5 point de Recall@1 sans coût de
  latence** à 1 requête ; bge-large coûte 2× en latence pour +0,6 point. bge-base serait
  le meilleur choix. Les mesures déjà faites gardent bge-small (le LLM domine la latence
  et Recall@3 varie peu) ; à dire clairement dans le rapport.

### FAISS IVF-PQ entraîné sur GPU (`results/faiss_scaling_gputrain.jsonl`)

| Vecteurs | Construction GPU | Construction CPU (32 threads) | Recherche GPU, 1 requête | Recall@1 / @10 |
|---|---|---|---|---|
| 2k | 2,8 s | – | 0,21 ms | 0,624 / 0,904 |
| 100k | 4,9 s | – | 0,23 ms | 0,554 / 0,879 |
| 1M | **15 s** | **1 847 s (31 min)** | 0,30 ms | 0,578 / 0,880 |

- Construire l'index est ~120× plus rapide sur GPU à 1M vecteurs : c'est là que le GPU
  change vraiment la donne pour la recherche vectorielle (réindexation d'un gros corpus).
- Le Recall varie un peu par rapport à l'entraînement CPU (k-means initialisé autrement) :
  0,548 → 0,578 à 1M. Comparer à l'intérieur d'une même série.
- Recherche : 0,2–0,3 ms quelle que soit la taille, négligeable devant le LLM.

### llama.cpp sur A100 (GGUF, `--cache-ram 0 --kv-unified`)

| | 9B BF16 | 9B Q8_0 (INT8) | 9B Q4_K_M (INT4) | MoE Q4_K_M | MoE INT4 · vLLM |
|---|---|---|---|---|---|
| TTFT pipeline (p50) | 146 ms | 212 ms | 197 ms | 206 ms | 100 ms |
| TPOT, 1 utilisateur | 13,6 ms | 9,0 ms | 7,5 ms | **6,6 ms** | 7,5 ms |
| Débit, 16 utilisateurs | 257 tok/s | 205 tok/s | 218 tok/s | 199 tok/s | 634 tok/s |
| Débit, 64 utilisateurs | 312 tok/s | 213 tok/s | 220 tok/s | 218 tok/s | **846 tok/s** |
| EM / F1 | 40,5 / 62,9 | 41,5 / 63,6 | 34,9 / 59,7 | 68,7 / 78,8 | 67,7 / 78,1 |

- **À 1 utilisateur, llama.cpp vaut vLLM** pour le décodage (MoE : 6,6 ms contre 7,5 ms),
  mais son prefill est ~2× plus lent (TTFT ~200 ms contre 100 ms).
- **Sous charge, vLLM sert ~4× plus** (846 contre 218 tok/s pour le MoE) : batching continu
  et cache KV paginé. llama.cpp plafonne dès 16 utilisateurs.
- **Quantification (9B, même moteur)** : à 1 utilisateur, moins d'octets = décodage plus
  rapide (13,6 → 9,0 → 7,5 ms). Sous charge, c'est l'inverse : les versions quantifiées
  plafonnent à ~215 tok/s contre 312 en BF16. Hypothèse : avec plusieurs requêtes le calcul
  domine, et la déquantification INT8/INT4 coûte du calcul. À vérifier par profilage.
- Qualité : INT8 sans perte (F1 63,6 contre 62,9), INT4 −3 points. Le MoE en Q4_K_M garde
  sa qualité (F1 78,8).
- Les runs avant correction sont dans `results/bench/llamacpp_prompt_cache/` (TTFT de 1–2 s).

### Comparaison d'architectures : T4 contre A100 (llama.cpp, Qwen3.5-9B)

T4 (Turing, 16 Go, 320 Go/s, 65 TFLOPS FP16) contre A100 (Ampere, 40 Go, 1 555 Go/s,
312 TFLOPS BF16). Même binaire llama.cpp (compilé pour sm75 et sm80), mêmes GGUF, même
client. Le BF16 (18 Go) ne tient pas sur un T4 de 16 Go : seulement Q8_0 et Q4_K_M.

| | Q4_K_M · A100 | Q4_K_M · T4 | Q8_0 · A100 | Q8_0 · T4 |
|---|---|---|---|---|
| TTFT pipeline (p50) | 197 ms | 608 ms | 212 ms | 607 ms |
| TPOT, 1 utilisateur | 7,5 ms | 29,1 ms | 9,0 ms | 35,9 ms |
| Débit, 64 utilisateurs | 220 tok/s | 69 tok/s | 213 tok/s | 69 tok/s |
| EM / F1 | 34,9 / 59,7 | 35,4 / 60,1 | 41,5 / 63,6 | 42,1 / 63,9 |

- Décodage : l'A100 est **3,9 à 4,0× plus rapide**, proche du rapport des bandes passantes
  (4,9×) : le décodage suit la mémoire, quelle que soit l'architecture.
- Prefill (TTFT) : **~3× plus rapide** sur A100 ; rapport des pics de calcul 4,8×, mais le
  TTFT de llama.cpp contient aussi des coûts fixes (CPU, HTTP) qui ne changent pas.
- Débit sous charge : plafond à 69 tok/s sur T4 contre ~215 sur A100 (3,2×).
- Qualité identique sur les deux GPU (mêmes poids, décodage glouton) : l'architecture ne
  change que la vitesse.
- Pour un utilisateur, le T4 donne encore une réponse en ~1 s (TTFT 0,6 s + ~13 tokens à
  30 ms) : utilisable pour une démo, pas pour servir du monde.

### Ce qu'on en retient

- **Effet du moteur** : même 7B, transformers 22,2 ms/token → vLLM 12,6 ms/token.
  vLLM atteint ~78 % de la bande passante de l'A100 (15,2 Go lus par token), transformers ~44 %.
- **Prefill limité par le calcul** : ~160 TFLOPS pour le 7B dans transformers, la moitié
  du pic BF16 (312 TFLOPS).
- **MoE** : 1,7× plus rapide par token à 1 utilisateur et +4 points de F1, mais
  **l'avantage disparaît en charge** : avec plusieurs requêtes, les tokens activent des
  experts différents, donc plus de poids lus par pas de décodage.
- **Prefill du MoE 2× plus lent** que le 7B : cause non expliquée (kernels INT4 des
  experts ? attention linéaire ?). À profiler avec Nsight Systems.
- **FP8 sur 2 GPU** ≈ INT4 sur 1 GPU : par GPU, l'INT4 est deux fois plus efficace.
  Sur Ampere le FP8 n'est qu'un stockage (W8A16), pas de calcul FP8.
- Partager le GPU a un coût : l'embedding passe de 8,7 à ~13–16 ms quand le serveur LLM
  occupe le même GPU.
- Cibles : TPOT < 50 ms tenu jusqu'à 32 utilisateurs ; TTFT p99 < 1 s jusqu'à 16.

### En cours / à faire

- [en cours] FAISS : 1er run dans `results/faiss_scaling_run1.jsonl` (GPU valides, CPU
  suspects : 1 seul thread). Relance faite avec 32 threads : 11 cas sur 12 mesurés, manque IVF-PQ 1M GPU.
  GPU : Flat à 1M = 5 ms par requête contre 120 ms sur CPU (1 thread) ; IVF-PQ à 100k
  = 0,24 ms mais Recall@1 0,548 au lieu de 0,686.
- [fait] Qwen3.5-9B BF16 et Qwen3.5-27B INT4.
- [fait] SGLang 0.5.10 : MoE INT4 (FP16) et 9B BF16.
- [à faire] llama.cpp (compilation CUDA 12.8 sur FT3, GGUF du MoE).
- [à faire] Nsight Systems sur le prefill du MoE, analyse roofline.
- [à faire] Cache de préfixe et reranker (latence contre qualité).
- [à faire] GPU d'une autre architecture (pas disponible sur FT3).
- [à faire] Rapport, figures générées par script depuis `results/` (`python -m rag.summarize` résume déjà tout).

Présentation roadmap (point d'avancement) : https://claude.ai/artifact/5R9AUsEVskDsAdLKoeVNXc
(privée par défaut, la partager depuis la page).
