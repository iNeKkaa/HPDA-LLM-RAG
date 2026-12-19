# Structure proposée du rapport final — Optimisation GPU d'un système LLM + RAG

> **Projet PAH « Déploiement IA HPML »** · CY Tech ING3 (2026–2027) · **Rendu : 20 décembre 2026**  
> **Auteurs** : Antoine Metz (`@iNeKkaa`, Session A), Nathan Poireault (`@poireaultn`, Session B), Thierry Berard (`@ThryB64`)  
> **Note de coordination** : Cette structure reprend le squelette de [`report/PLAN.md`](report/PLAN.md) en l'actualisant avec l'ensemble des **Phases 1, 2 et 3**, une vulgarisation claire de chaque mécanisme, le cheminement chronologique complet et les figures associées.

---

## Fil conducteur du rapport

**Comment concevoir et optimiser sur GPU un assistant de questions-réponses RAG interactif qui répond en moins d'une seconde au premier utilisateur (`TTFT p95 < 1 s`), reste fluide à la lecture (`TPOT p95 < 50 ms`), tient sur une seule A100 40 Go pour passer à l'échelle (`1 → 64 utilisateurs`) et améliore ou conserve sa qualité (`Recall@k`, `EM/F1`) ?**

Chaque section suit la règle du groupe : **poser une question précise, expliquer simplement le mécanisme sous-jacent, puis trancher avec la mesure reproductible obtenue sur FT3.**

---

## 1. Introduction & Cadrage du besoin (~1 page)

- **Le problème posé** : l'objectif n'est pas de construire une interface web, mais d'optimiser la chaîne complète d'exécution GPU d'un pipeline RAG sur un nœud de calcul.
- **Le scénario visé et ses contraintes mesurables** :
  - **Réactivité** : `TTFT perçu p95 < 1 s` (priorité donnée par le professeur au temps avant le premier mot).
  - **Fluidité** : `TPOT p95 < 50 ms`.
  - **Montée en charge** : `1 → 64 utilisateurs` simultanés.
  - **Empreinte mémoire** : tout le pipeline (`embedding + FAISS + reranker + LLM + KV cache`) doit cohabiter sur **1× A100-PCIE-40GB** (`≤ 40 Go`).
  - **Qualité** : ne pas dégrader la recherche (`Recall@k`, `MRR`) ni la réponse (`EM / F1`, garde-fou `F1 ≥ F1_réf − 3`).
- **Demandes spécifiques du professeur intégrées au cheminement** :
  1. Priorité au **TTFT perçu** et suivi de **Recall@k**.
  2. Étude comparative de **Qwen4-35B-A3B** (table Engram en RAM CPU) face à **Qwen3.5-35B-A3B**.
  3. **Quantification maison en INT4** calibrée sur notre tâche (au lieu de se limiter aux presets téléchargés).
  4. **Fine-tuning supervisé LoRA** sur SQuAD *train* et mesure du gain après passage en INT4.
- **Annonce du cheminement en 3 phases** :
  - *Phase 1* : explorer les modèles, moteurs, quantification et briques RAG autour d'une baseline rigoureuse.
  - *Phase 2* : chercher méthodiquement les 3 configurations optimales (`pro-TTFT`, `pro-TPOT`, `mid`) pour nos deux MoE puis les valider sous charge et au profileur.
  - *Phase 3* : fabriquer notre propre quantification INT4 calibrée SQuAD puis spécialiser nos modèles par fine-tuning LoRA.

---

## 2. Fonctionnement du système RAG et protocole de mesure (~2–3 pages)

### 2.1 Fonctionnement simple de notre système (de la question à la réponse)
- Schéma clair du pipeline complet (`Question → Embedding → FAISS → Reranker optionnel → Prompt → LLM Prefill → LLM Decode → Réponse`).
- Vulgarisation de chaque étape :
  1. **Embedding** : transforme une phrase en un vecteur numérique pour comparer le sens des textes (fait une fois sur le corpus, puis à la volée sur chaque question).
  2. **FAISS** : trouve en moins d'une milliseconde les *k* passages les plus proches par produit scalaire.
  3. **Reranker (optionnel)** : un petit modèle lit ensemble `[question + passage]` pour reclasser finement *N* candidats et ne garder que les plus sûrs (ex. `5 → 1`).
  4. **Prompt commun (`rag/prompt.py`)** : consigne courte + *k* passages numérotés + question (`thinking` désactivé pour éviter des centaines de tokens cachés).
  5. **LLM (Prefill + Decode)** : lit le prompt d'un coup (*prefill*, produit le 1er mot = **TTFT LLM**), puis écrit la réponse mot à mot (*decode* = **TPOT**).
- **Loi d'Amdahl en RAG** : même avec un LLM très rapide, le coût fixe des étapes avant le LLM (`~10–27 ms`) reste incompressible ; de plus, sur des réponses courtes (`~7–13 tokens`), le TTFT représente ~70 % du temps total.

### 2.2 Jeu de données, métriques et rigueur expérimentale sur FT3
- **SQuAD v1.1** : `2 067` paragraphes uniques de la validation forment le corpus ; `200` questions tirées avec graine fixe (`5` d'échauffement CUDA ignorées + **`195` mesurées** identiques partout). Le split *train* est strictement réservé à la calibration et au fine-tuning (zéro fuite de données).
- **Métriques** : `TTFT` vs `TTFT perçu` (`embed + search + rerank + TTFT LLM`), `TPOT`, `e2e p50/p95`, débit agrégé (`tok/s`), `Recall@k`, `EM`, `F1`.
- **Environnement CESGA FT3** :
  - GPUs **A100-PCIE-40GB** (`39,49 Gio` utiles, `1 555 Go/s` HBM2e, `312 TFLOPS` BF16, pas de FP8 matériel natif) et **T4** (`16 Go`, `320 Go/s`).
  - Driver 570 → **CUDA ≤ 12.8** (explique le blocage volontaire et documenté en `vLLM 0.19.1` et `SGLang 0.5.10` ; incompatibilité de TensorRT-LLM / vLLM ≥ 0.20 compilés pour CUDA 13).
  - Règle Slurm (`32 CPU` par GPU jusqu'à 2 GPUs), 1 job = serveur en local + client commun (`rag/generator_api.py`), 3 runs par palier sous charge avec graines différentes (pour ne pas fausser le TTFT par le prefix cache), résultats bruts JSONL versionnés.

---

## 3. Comprendre le GPU : Prefill, Décodage et Roofline (~2 pages)

- **Deux régimes physiques opposés sur le même GPU** :
  - **Prefill (*compute-bound*)** : tous les tokens du prompt entrent en parallèle → grosses multiplications **matrice × matrice (GEMM)** qui visent le pic de calcul des Tensor Cores (`312 TFLOPS`). Le TTFT dépend donc surtout de la **longueur du prompt**.
  - **Décodage (*memory-bandwidth-bound*)** : génère 1 token à la fois par requête → **matrice × vecteur (GEMV)**. Les unités de calcul attendent que les poids traversent le bus mémoire VRAM (`1 555 Go/s`). Le TPOT dépend donc surtout du **nombre d'octets de poids lus**.
- **Le KV cache** : pourquoi le serveur garde en VRAM les vecteurs Clés/Valeurs des tokens déjà lus pour éviter de recalculer tout l'historique à chaque nouveau mot.
- **Analyse Roofline (`rag/roofline.py`, `results/profiling/kernels.jsonl`)** :
  - Modèle dense 7B : prefill à `~43 %` du pic de calcul (`160 TFLOPS`), décodage vLLM à `~1,13 To/s` sur `1,55 To/s` (~78 % de la bande passante).
  - MoE `Qwen3.5-35B-A3B` : prefill à seulement **`~12,6–13 %` du pic** (explique pourquoi le MoE est 2× plus lent au prefill que le 7B malgré moins de paramètres actifs : petits GEMM d'experts éparpillés + surcharge de lancement).
- **Preuve matérielle : T4 (Turing) contre A100 (Ampere)** *(Figure `docs/figures/t4_vs_a100.png`)* :
  - Sur `Qwen3.5-9B` (`llama.cpp`), passer de la T4 (`320 Go/s`) à l'A100 (`1 555 Go/s`, rapport `4,9×`) accélère le TPOT d'un facteur **`3,9–4,0×`** (`29,1 → 7,5 ms` en Q4_K_M ; `35,9 → 9,0 ms` en Q8_0) et le débit de `3,2×` (`69 → 220 tok/s`), à qualité rigoureusement identique.

---

## 4. Phase 1 : Cheminement d'exploration — Modèles, Moteurs et Briques RAG (~4 pages)

*Cette partie retrace toutes les décisions initiales prises en Phase 1 avant d'optimiser en Phase 2.*

### 4.1 L'effet pur du moteur : `transformers` vs `vLLM` vs `SGLang` vs `llama.cpp`
- **Baseline naïve (`Qwen2.5-7B` dans `transformers`) vs `vLLM`** : même modèle en BF16 → le décodage passe de `22,2` à **`12,6 ms/tok`**, grâce à **PagedAttention** (pas de fragmentation VRAM du KV cache), au **continuous batching** et aux **CUDA graphs** (rejeu d'un pas complet sans latence CPU noyau par noyau). Le prefill change peu (`54 → 51 ms`).
- **Comparaison des moteurs sous charge (`1 → 64 users`)** *(Figure `docs/figures/debit_charge.png`)* :
  - `vLLM` (`846 tok/s` sur MoE INT4 à 64 users) vs `llama.cpp` (`218 tok/s` : compétitif à 1 user à `6,6 ms` TPOT, mais plafonne dès 16 users faute de batching continu équivalent) vs `SGLang 0.5.10` (TTFT plus élevé à `259 ms`).

### 4.2 Choix de l'architecture LLM : MoE hybride vs denses & cas `Qwen4`
- **Dense 9B (`Qwen3.5-9B`), Dense 27B (`Qwen3.5-27B INT4`), MoE 35B-A3B (`Qwen3.5-35B-A3B`)** :
  - Le `9B BF16` est trop juste en qualité (`F1 = 63,5`).
  - Le `27B INT4` sature à `202 tok/s` (64 users) et `TTFT = 228 ms` (tous les 27B poids lus à chaque token).
  - Le **MoE 35B-A3B** (40 couches hybrides **30 `linear_attn` Gated DeltaNet + 10 `self_attn`**, **256 experts dont 8 actifs + 1 `shared_expert`**, soit ~3B actifs/token) offre **`F1 = 78,5`** et `6,9 ms/tok` à 1 user, mais perd son avance sous charge car 64 requêtes simultanées activent presque tous les experts (à INT4 égal à 1 user, `Qwen2.5-7B INT4` écrit plus vite : `5,8` vs `6,9 ms`, mais le MoE garde `+6 pts` de F1).
- **Déploiement d'une architecture atypique : `Qwen4-35B-A3B` (`llama.cpp`)** :
  - Sa table d'n-grammes **Engram** (`41 Go` BF16 / `11,5 Go` IQ4_NL) vit en **RAM CPU** (piste « partage mémoire CPU/GPU »).
  - Résultat clé : la lire sur disque avec `--lazy-mode on` donne un TTFT de `899 ms` ; la charger en RAM CPU (`--lazy-mode off`) divise le TTFT par 3,7 (`242 ms`, `F1 = 68,2`).

### 4.3 Étude unitaire des briques RAG (lots B1 à B4 et FAISS)
- **Recherche vectorielle (`FAISS` CPU vs GPU, 2k → 1M vecteurs)** : sur `2 000` passages SQuAD, le CPU (`0,2 ms`) suffit ; à **1 million** de vecteurs, l'index `Flat` passe de `123 ms` (CPU) à **`5 ms` (GPU)**. `IVF-PQ` tombe à `0,24 ms` à 100k mais perd 14 pts de Recall@1 (`0,686 → 0,548`). (`cuVS` documenté comme non testable sous Python 3.10).
- **Top-k (`k = 1, 3, 5, 10`) & Cache de préfixe (lot B1)** *(Figure `docs/figures/topk_compromis.png`)* :
  - Passer à `k=1` coupe le TTFT LLM de `98 → 55 ms` mais effondre le F1 (`78,5 → 68,2`, hors garde-fou). `k=3` était le compromis initial.
  - Cache de préfixe mesuré sur 7B : seulement `1–4 ms` de gain car dans un RAG seule la consigne système est commune (le contexte change à chaque question).
- **Reranker (lot B3)** : pourquoi un cross-encodeur lit `[question + passage]` en entier contrairement à FAISS (produit scalaire de 2 vecteurs indépendants).
  - Anomalie documentée : `BAAI/bge-reranker-base` dégrade Recall@3 (`0,872 → 0,646`) sur SQuAD (confirmé en FP32 et CPU : décalage de domaine).
  - Succès de **`cross-encoder/ms-marco-MiniLM-L6-v2`** (`22M`) : Recall@1 `0,71 → 0,85`, F1 `78,5 → 81,2` (+13 ms sur 20 candidats) et même `83,9` en top-3 ; comparé à `Qwen3-Reranker 0.6B/4B` (précis mais 124–495 ms, rédhibitoire pour le TTFT).
- **Embedding (lot B4) & partage VRAM** : `bge-large` coûte `+5 ms` d'embedding mais rapporte **`+4 pts` de F1** (`82,2`). Ralentissement observé quand l'embedding cohabite avec vLLM (`8,7 ms` seul vs `13–19 ms` sur GPU partagé).
- **Speculative decoding (lot B2)** : la tête MTP (`MTP-3`) réduit le TPOT de ~35 % (`6,9 → 4,5 ms`) pour `+10 ms` de TTFT LLM.

*(Figure de synthèse Phase 1 : `docs/figures/ttft_percu.png` — décomposition en barres empilées du TTFT perçu).*

---

## 5. Phase 2 : Optimisation systématique (`pro-TTFT`, `pro-TPOT`, `mid`), tenue en charge et profilage (~4 pages)

### 5.1 Méthodologie de recherche en 3 étapes + garde-fou qualité
- Protocole commun (`rag/configs.py`, garde-fou `F1 ≥ F1_réf − 3`) sur les 2 modèles principaux (`Qwen4` sur `llama.cpp` et `Qwen3.5` sur `vLLM`).
- **Cheminement itératif sur `Qwen3.5-35B-A3B` (26 configurations mesurées)** :
  1. *Étape 1 — Leviers unitaires (10 configs)* : découverte d'un **palier brutal de prefill MoE** entre `k=1`/`k=2` (`54,4 ms`, 401 tok) et `k=3` (`98,4 ms`, 566 tok) → ajout de **`k2`** qui atteint **`67,9 ms` TTFT perçu (−39 %) et `F1 = 75,5`**. Preuve matérielle des CUDA graphs : `--enforce-eager` multiplie le TPOT par 10× (`7,0 → 72,1 ms`). `MiniLM 20→1` (`rr20-k1`) réduit le prompt à 217 tok (`81,6 ms`, `F1 = 80,5`).
  2. *Étape 2 — Combinaisons (10 configs)* : `large-k2` (sans reranker, **`75,0 ms` TTFT, `F1 = 79,3`**), `rr10-k1-mtp3` (**`TPOT = 4,4 ms/tok` (−37 %), `F1 = 81,0`**, champion `pro-TPOT`), vérification que toute tête MTP sur `k=2` fait franchir le palier prefill (`117–122 ms`).
  3. *Étape 3 — Affinage des bords (6 configs)* : **`rr5-k1`** (`218` tok, **`75,3 ms` TTFT perçu, `F1 = 80,4`**), **`large-rr5-k1`** (record absolu **`F1 = 82,8`, EM `71,8`**, Recall@1 `0,856` à `81,4 ms`), optimum MTP vérifié à **N = 3** (`5,8 → 4,4 → 5,1 ms` pour MTP-1/3/5), et `rr5-k1-mtp3` (**record e2e p95 = `163,6 ms`**).

### 5.2 Tenue en charge (`1 → 64 utilisateurs`) et Profilage PyTorch (`kernels.jsonl`)
- **Tableau bilan comparatif Phase 2 (1 user vs 64 users)** :

| Modèle · Config | Réglage | TTFT perçu (1 u) | TPOT (1 u) | e2e p50 (1 u) | F1 | Débit 64 u | TPOT 64 u |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 · réf | `k=3` | 258 ms | 10,4 ms | 340 ms | 68,2 | 188 tok/s | — |
| Qwen4 · `pro-TTFT` | `rr 20→1` + ubatch 1024 | **152 ms** | 10,4 ms | 233 ms | 69,5 | **327 tok/s** | 175,1 ms |
| Qwen4 · `pro-TPOT` | `MTP 3` | 265 ms | **7,2 ms** | 331 ms | 68,6 | 96 tok/s | — |
| Qwen4 · `mid` | `rr 20→1` + `MTP 2` | 162 ms | 7,7 ms | **221 ms** | 69,3 | 131 tok/s | — |
| Qwen3.5 · réf | `k=3` | 112 ms | 7,0 ms | 134 ms | 77,9 | 846 tok/s | 68,5 ms |
| Qwen3.5 · `pro-TTFT` | `k=2` (400 tok) | **68 ms** | 6,9 ms | **104 ms** | 75,5 | 1 188 tok/s | 46,6 ms |
| Qwen3.5 · `pro-TPOT` | `rr 10→1` + `MTP 3` | 86 ms | **4,4 ms** | 111 ms | 81,0 | 651 tok/s | 38,3 ms |
| Qwen3.5 · **`mid`** | **`rr 5→1` (250 tok)** | 75 ms | 6,9 ms | 108 ms | **80,4** | **1 503 tok/s** | **35,7 ms** |

- **3 enseignements forts validés sur les 2 modèles et 2 moteurs** :
  1. **Envoyer 1 seul passage choisi par MiniLM (`rr5-k1`)** est le levier universel : il gagne à la fois sur le **TTFT**, la **qualité F1**, et **+78 % de débit à 64 users** (`1 503 tok/s`, seul config sous les `50 ms` TPOT à 64 users et TTFT p99 `< 1 s` jusqu'à 32 users).
  2. **Le MTP s'effondre sous forte charge** : le profilage PyTorch (`kernels.jsonl`) explique pourquoi — à 1 user il coupe le temps GPU de décodage de **−37,5 % (`7 983 → 4 992 ms`)**, mais à 64 users la vérification des tokens spéculés sature le calcul (`1 503 → 651 tok/s` sur Qwen3.5 ; `327 → 96 tok/s` sur Qwen4).
  3. **Moteur contre modèle** : à 64 users, l'écart `1 503 vs 327 tok/s` vient surtout du **moteur** (`vLLM` ~4× devant `llama.cpp` même à modèle égal), alors que les `+11 pts` de F1 viennent du **modèle**.

### 5.3 Partage de la mémoire GPU entre composants (piste de l'énoncé)
- Cartographie exacte des `40 Go` de l'A100 sous `vLLM GPU_UTIL=0.85` : `~21 Go` poids MoE INT4 + `~11 Go` KV cache & CUDA graphs + `~3 Go` cohabitant hors-LLM (`bge-large` `~2,1 Go` ou `bge-small` + `MiniLM` + index FAISS) — et impact sur la latence d'embedding. Comparaison avec le split CPU RAM / GPU VRAM d'Engram sur Qwen4.

---

## 6. Formats de poids & Phase 3 : Quantification maison et Fine-tuning LoRA (~4 pages)

### 6.1 Comparaison des formats de poids sur `Qwen3.5-35B-A3B` (Étape 5)
- Synthèse claire (`results/quants_qwen35.jsonl`) sur les 3 configs finales (`k2`, `rr5-k1`, `large-rr5-k1`) :
  - **BF16 (`2×A100`, `38,3/40 Go`/GPU)** : prefill 2× plus lent (`139 ms`), OOM avec `bge-large`.
  - **FP8 (`2×A100 TP=2`)** : pourquoi il obtient quasiment les mêmes latences que `GPTQ-Int4` sur **1 seule A100** (pas de Tensor Cores FP8 sur Ampere → exécuté en `W8A16`, même ~18–21 Go lus par GPU, + coût `AllReduce` PCIe → **2× moins rentable** par GPU).
  - **GPTQ-Int4 vs AWQ-Int4 (`1×A100`)** : `GPTQ-Int4` garde la qualité du BF16 et devance légèrement `AWQ` en TPOT (`6,9` vs `7,1 ms`) et en F1 reranké (`80,5` vs `79,2`).
  - **INT8 W8A8 (`RedHatAI`)** : incompatibilité Pydantic documentée sous `vLLM 0.19.1` (`actorder: static` sur stratégie `channel`).

### 6.2 Quantification INT4 maison calibrée sur SQuAD *train* (demande du prof)
- Explication pédagogique simple :
  - Comment fonctionnent les noyaux **Marlin W4A16** (`4 bits` en VRAM par groupes de `128`, déquantification à la volée dans les registres GPU en 16 bits → même vitesse matérielle quelle que soit la calibration).
  - Comparaison des approches A & B calibrées avec les mêmes prompts RAG SQuAD *train* (`rag/calib.py`) :
    - **Qwen4 (`llama-imatrix` + `llama-quantize Q4_K_M`)** : sans imatrix `F1 = 64,5` → preset unsloth `68,2` → **notre imatrix SQuAD `69,8`** (+5,3 pts vs naïf).
    - **Qwen3.5 (`llmcompressor` `W4A16`, `rag/quantize_qwen35.py`)** : dépliage 3D→2D des `30 720` matrices d'experts routés en INT4 tout en laissant attention / `shared_expert` / routeur en BF16 (`21 Go`).
      - **RTN naïf (`22 min`)** : `F1 = 78,4` sur `k=3`, résiste jusqu'à `83,1` sur `large-rr5-k1` grâce au BF16 gardé sur les couches d'attention.
      - **GPTQ calibré SQuAD (`1 h 36`, Hessienne $H = 2 X^T X$)** : bat le preset Qwen sur la config calibrée `k=3` (**`F1 = 79,5` vs `78,3`, `EM = 69,2` vs `68,2`**) et rend le modèle plus concis (`−0,4 à −0,6 token/réponse`), réduisant le **bout-en-bout p95 de 10 à 17 ms** sur toutes les configs (jusqu'à **`195,2 ms`** sur `large-rr5-k1`).

### 6.3 Fine-tuning supervisé LoRA sur SQuAD *train* (`rag/finetune.py` & `rag/finetune_qwen35.py`)
- Explication simple : différence calibration vs entraînement, principe $y = Wx + \frac{\alpha}{r}BAx$ ($r=16, \alpha=32$, `lr=2e-4`, batch effectif `16`, 1 époque sur **`N=1 000`** exemples SQuAD *train*), pourquoi LoRA BF16 sur `2×A100` plutôt que QLoRA (experts 3D non supportés par `bitsandbytes`), greffe sur les **100 matrices d'attention** seulement (`60 linear_attn + 40 self_attn`, soit **`11,3 M` paramètres**, `0,032 %`), perte sur la réponse seule, copie préalable sur NVMe local `$TMPDIR` contre la lenteur `mmap` NFS (`1m13` de copie + `15 s` de chargement).
- **Originalité sur `Qwen3.5-35B-A3B`** : comme les 100 matrices d'attention sont restées en BF16 dans `gptq-squad`, la fusion `W' = W + (α/r)BA` s'applique **directement dans le modèle INT4 (`gptq-squad-lora-n1000`, 21 Go) sans re-quantification ni surcoût de calcul**. En revanche, le **LoRA dynamique (`--enable-lora`)** est incompatible avec les noyaux **Marlin W4A16** sous `vLLM 0.19.1` (`FusedMoEWithLoRA` exige `TritonExperts`), ce qui valide encore davantage la fusion directe BF16.
- **Résultats finaux (`N=1 000`, 195 questions SQuAD *validation*, 1×A100)** :
  - Entraînement `Qwen3.5` (`12731371`, `52 min 25 s` au total dont `29 min` pour les 63 pas, perte `0,902 → 0,101`, GPU 0 `33,1 Gio` / GPU 1 `32,3 Gio`) et évaluation `12731372` (`8 min 51 s`, `results/finetune_qwen35.jsonl`) :

| Modèle · Moteur | Config RAG | EM avant → après | F1 avant → après | TPOT p50 | e2e p50 | e2e p95 | Tok. gén. |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen4** · `llama.cpp` (`imat`) | `ref (k=3)` | 49,2 → **74,9** (+25,7) | 69,8 → **81,6** (+11,8) | 9,7 → 10,6 ms | 349 → **291 ms** | 556 → **390 ms** | 11,9 → 5,4 |
| **Qwen4** · `llama.cpp` (avant : preset unsloth, après : `imat` + LoRA) | `cfg-mid` (reranker → 1, MTP 2) | 48,7 → **77,4** | 69,3 → **82,7** | 7,7 → 7,9 ms | 219 → **197 ms** | – | – |
| **Qwen3.5** · `vLLM` (`gptq-squad`) | `ref (k=3)` | 69,2 → **75,9** (+6,7) | 79,5 → **80,7** (+1,2) | 6,85 → **6,85 ms** | 134,6 → **129,0 ms** | 247,2 → **188,1 ms** | 7,44 → 5,58 |
| **Qwen3.5** · `vLLM` (`gptq-squad`) | `k2` | 64,1 → **73,8** (+9,7) | 74,8 → **78,6** (+3,8) | 6,87 → **6,87 ms** | 103,8 → **95,9 ms** | 215,9 → **163,7 ms** | 7,70 → 5,46 |
| **Qwen3.5** · `vLLM` (`gptq-squad`) | `rr5-k1` | 70,3 → **78,5** (+8,2) | 80,4 → **84,3** (+3,9) | 6,85 → **6,79 ms** | 104,0 → **97,1 ms** | 203,7 → **159,1 ms** | 7,26 → 5,66 |
| **Qwen3.5** · `vLLM` (`gptq-squad`) | **`large-rr5-k1`** | 71,8 → **80,0** (+8,2) | 82,8 → **85,8** (+3,0) | 6,84 → **6,79 ms** | 109,6 → **103,2 ms** | 195,2 → **159,8 ms** | 6,98 → 5,55 |

- **Enseignements clés** :
  1. **Zéro surcoût de calcul et −35 à −59 ms en p95** : TPOT inchangé (`6,79–6,87 ms`), réponses ~25 % plus courtes (extraits exacts façon SQuAD : `~2,8` mots vs `~4,1` mots) → `k2` et `rr5-k1` passent sous **100 ms e2e p50**.
  2. **Record absolu du projet** : `Qwen3.5 large-rr5-k1 + LoRA` atteint **85,8 % F1 / 80,0 % EM** à **103,2 ms p50** sur 1×A100 (28 améliorées / 6 dégradées ; **+3,1 F1 et ~1,9× plus rapide** que la meilleure config Qwen4 + LoRA, `cfg-mid` : F1 `82,7`, `197 ms`).
  3. **Effet sur l'abstention** : sur `ref (k=3)`, `F1 = 0` passe de `26 → 30` (comme sur Qwen4 `20 → 27`), car SQuAD *train* n'inclut pas de questions sans réponse. Sur `rr5-k1` (retrieval plus propre), `F1 = 0` baisse même (`25 → 24`, 30 améliorées / 6 dégradées) car le LoRA corrige aussi des refus trop prudents.

---

## 7. Recommandations finales, Limites et Conclusion (~2 pages)

### 7.1 Matrice de recommandation (Peu d'utilisateurs vs Beaucoup d'utilisateurs)
| Besoin prioritaire | 1 – 4 utilisateurs (latence unitaire) | 16 – 64 utilisateurs (débit & capacité) |
|---|---|---|
| **TTFT minimal** | `Qwen3.5 k=2 + LoRA` (`95,9 ms` e2e p50, F1 `78,6`) ou `rr5-k1 + LoRA` (`97,1 ms`, F1 `84,3`) | **`Qwen3.5 cfg-mid (rr5-k1)`** : TTFT p99 `378 ms` (16 u), `664 ms` (32 u) |
| **TPOT minimal** | `Qwen3.5 rr10-k1-mtp3` (**`4,4 ms/tok`**, F1 `81,0`) | **`cfg-mid` sans MTP** (`35,7 ms` à 64 u, < 50 ms cible) |
| **Qualité maximale** | **`Qwen3.5 large-rr5-k1 + LoRA`** (**F1 `85,8`, EM `80,0`**, `103 ms` e2e p50 / `160 ms` p95) | `large-rr5-k1 + LoRA` / `rr5-k1 + LoRA` (218 tok, `~1 500 tok/s`) |
| **Format & Matériel** | **`gptq-squad-lora-n1000` (1×A100, 21 Go)** : INT4 + LoRA fusionné sans re-quantification | **GPTQ-Int4 sur 1×A100** (2× moins de GPUs que FP8) |

### 7.2 Limites assumées et perspectives
- Corpus unique et restreint (SQuAD validation : `2 067` passages sur `48` articles) → sur de vrais corpus d'entreprise (`1M+` passages), activer `FAISS GPU Flat`.
- Outils limités par le cluster : `CUDA 12.8` figeant `vLLM 0.19.1` et `SGLang 0.5.10` (`TensorRT-LLM` non déployable, `W8A8` incompatible) ; `nsys` bloqué sur les sous-processus Python de `vLLM` (résolu via le profileur PyTorch intégré et `nsys` sur `llama.cpp`) ; `cuVS` non testé sous Python 3.10 ; consommation électrique (Joules/requête) non mesurée.
- Perspectives matérielles : migration vers **Hopper H100** ou **Blackwell** pour débloquer le vrai calcul **FP8 / FP4 natif** (Tensor Cores) et multiplier encore le prefill du MoE.

---

## Annexe — Figures à inclure & Répartition de rédaction proposée

### Figures générées dans `docs/figures/` via `python -m rag.figures` (9 figures)
1. `docs/figures/ttft_percu.png` — Barres empilées du TTFT perçu par variante (Phase 1).
2. `docs/figures/topk_compromis.png` — Compromis top-*k* Recall / F1 / TTFT (Phase 1).
3. `docs/figures/debit_charge.png` — Montée en charge `1 → 64 users` (Phase 1).
4. `docs/figures/t4_vs_a100.png` — Comparaison T4 vs A100 (Phase 1).
5. `docs/figures/phase2_pareto_qwen35.png` — Front de Pareto `Qwen3.5` (26 configs, Phase 2).
6. `docs/figures/phase2_charge_configs.png` — Charge `1 → 64 users` des configs retenues (`Qwen3.5` vs `Qwen4`, Phase 2).
7. `docs/figures/phase2_formats_poids.png` — Comparaison des formats de poids sur `Qwen3.5` (Phase 2).
8. `docs/figures/phase3_quant_maison.png` — Quantification INT4 maison (`RTN` vs `GPTQ SQuAD` vs `Preset` sur F1 & p95, Phase 3).
9. `docs/figures/phase3_lora_qwen35.png` — Fine-tuning LoRA `N=1 000` avant/après sur `Qwen4` et `Qwen3.5` (F1/EM & p95, Phase 3).
*(+ figure Roofline A100 générée séparément dans `results/profiling/roofline.png` via `rag.roofline`).*

### Répartition suggérée pour la rédaction (18–20 décembre)
| Qui | Sections prises en charge |
|---|---|
| **Antoine** | Sections 1, 2, 3, partie `Qwen4` / `llama.cpp` / `Engram` / `FAISS` (Section 4 & 5), quantification maison `llama.cpp` + LoRA `Qwen4` (Section 6) |
| **Nathan** | Briques Retrieval B1–B5 (Section 4), exploration complète `Qwen3.5` / `vLLM` + charge + profilage MTP + partage GPU (Section 5), formats de poids + `GPTQ` maison + LoRA `Qwen3.5` (Section 6), matrice finale (Section 7) |
| **Thierry** | Relecture transversale, uniformisation des schémas / figures (`rag/figures.py`) et synthèse / limites (Sections 1 & 7) |
