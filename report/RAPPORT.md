---
title: "Optimisation GPU d'un assistant LLM + RAG"
subtitle: "Projet PAH « Déploiement IA HPML » · CY Tech ING3 · 20 décembre 2026"
author: "Antoine Metz, Nathan Poireault, Thierry Berard"
lang: fr
---

> **Note de rédaction (à retirer avant rendu).** Structure commune : `report/STRUCTURE_RAPPORT_B.md`.
> Rédigé par Antoine : sections 1, 2, 3, 4.2, 4.3 (FAISS), 5.2 (Qwen4), 6.2 et 6.3 (Qwen4), 6.4,
> premier jet de la section 7. Les blocs « **[Nathan]** » restent à écrire par Nathan.
> Chiffres : `docs/JOURNAL.md` et `results/*.jsonl`.

# 1. Introduction

On veut un assistant de questions-réponses sur une base documentaire. L'utilisateur pose une
question ; le système retrouve les passages utiles (RAG, *retrieval-augmented generation*) et un
LLM rédige la réponse à partir d'eux. Le sujet n'est pas l'interface, mais **la chaîne
d'exécution sur GPU** : où part le temps, pourquoi, et comment le réduire sans perdre en qualité.

Objectifs mesurables, fixés au départ :

| Critère | Cible | Pourquoi |
|---|---|---|
| TTFT perçu p95 (temps avant le premier mot, recherche comprise) | < 1 s | priorité donnée par le prof : c'est ce que l'utilisateur ressent |
| TPOT p95 (temps entre deux mots) | < 50 ms | lecture fluide, plus rapide que la lecture humaine |
| Charge | 1 à 64 utilisateurs | un service, pas une démo |
| Qualité | Recall@k, EM, F1 au moins égaux | optimiser sans dégrader |

Le projet s'est déroulé en trois phases : **(1)** explorer les modèles, moteurs et briques du
RAG autour d'une référence ; **(2)** chercher méthodiquement trois configurations par modèle
(meilleur TTFT, meilleur TPOT, compromis) et les tester sous charge ; **(3)** à la demande du
prof, **quantifier nous-mêmes en INT4** puis **spécialiser les modèles par fine-tuning LoRA**.
Deux modèles MoE de 35 milliards de paramètres ont été suivis en parallèle : Qwen3.5-35B-A3B
servi par vLLM (Nathan) et Qwen4-35B-A3B servi par llama.cpp (Antoine).

# 2. Le système et la méthode de mesure

## 2.1 De la question à la réponse

![Trajet d'une question (TTFT perçu par variante)](../docs/figures/ttft_percu.png)

1. **Embedding** (bge-small ou bge-large) : la question devient un vecteur. Les 2 067 passages
   du corpus ont été encodés une fois pour toutes.
2. **Recherche FAISS** : produit scalaire entre la question et tous les passages, on garde les
   *k* plus proches. Moins d'une milliseconde sur notre corpus.
3. **Reranker** (optionnel) : un petit modèle (MiniLM, 22 M paramètres) lit chaque couple
   *(question, passage)* ensemble et les reclasse. Plus précis que FAISS, qui compare deux
   vecteurs calculés séparément ; plus cher, donc appliqué à quelques candidats seulement.
4. **Prompt** (`rag/prompt.py`, identique partout) : consigne courte, passages numérotés,
   question. Le mode « réflexion » des modèles Qwen est coupé (sinon des centaines de tokens
   invisibles avant la réponse).
5. **LLM, en deux temps** : il lit tout le prompt d'un coup (*prefill*, qui donne le premier
   mot), puis écrit la réponse mot à mot (*decode*).

**TTFT perçu = embedding + recherche + reranker + prefill.** Sur nos réponses courtes (5 à 13
tokens), ce TTFT représente l'essentiel du temps total : c'est bien lui qu'il faut attaquer.

## 2.2 Données, métriques, protocole

- **SQuAD v1.1** : le corpus est formé des 2 067 paragraphes du split *validation* ; 200
  questions tirées avec une graine fixe (5 d'échauffement ignorées, **195 mesurées**, les
  mêmes pour toutes les expériences). Le split *train* sert uniquement à la calibration et au
  fine-tuning : aucune question de test n'est vue avant la mesure.
- **Qualité** : Recall@k (le bon passage est-il dans les *k* envoyés ?), EM (réponse mot pour
  mot), F1 (recouvrement des mots). Garde-fou des phases 2 et 3 : F1 ≥ F1 de référence − 3.
- **Vitesse** : TTFT, TTFT perçu, TPOT, bout en bout, en médiane (p50) et p95 ; débit en
  tokens/s sous charge (3 runs par palier, graines différentes).
- **Rigueur** : un job Slurm par expérience, le serveur et le client tournent sur le même
  nœud, la référence est **remesurée dans chaque série** (le bruit entre jobs atteint
  ±25 ms de TTFT), tous les résultats bruts sont versionnés (`results/*.jsonl`).

## 2.3 L'environnement : le cluster FT3 (CESGA)

- GPU **A100-PCIE-40GB** : 1 555 Go/s de bande passante mémoire, 312 TFLOPS en BF16, **pas
  d'unités FP8** (architecture Ampere). Quelques **T4** (Turing, 320 Go/s) pour comparer.
- Pilote limité à **CUDA 12.8** : d'où vLLM 0.19.1 et SGLang 0.5.10 ; TensorRT-LLM et les
  versions récentes de vLLM (compilées pour CUDA 13) ne sont pas déployables.
- Trois niveaux de stockage, qu'il a fallu apprendre à utiliser : le **Store** (500 Go, réseau,
  lent), **Lustre** (rapide, mais quota pratique de ~50 Go) et le **disque local des nœuds**
  (780 Go, très rapide, effacé à la fin du job). Les gros modèles (113 Go en BF16) sont donc
  téléchargés ou copiés sur le disque local au début de chaque job : télécharger depuis
  Hugging Face (5 min 30) est même plus rapide que copier depuis notre Store (~11 min).

# 3. Comprendre le GPU : prefill, decode et roofline

## 3.1 Deux régimes sur le même GPU

- **Prefill : limité par le calcul.** Tous les tokens du prompt passent en même temps : ce
  sont des produits *matrice × matrice*, où chaque poids lu sert à des centaines de calculs.
  Le GPU peut approcher son pic de calcul. Conséquence : **le TTFT dépend de la longueur du
  prompt.**
- **Decode : limité par la mémoire.** On produit un token à la fois : produits
  *matrice × vecteur*, chaque poids lu ne sert qu'à un calcul. Les unités de calcul attendent
  les poids. Conséquence : **le TPOT dépend du nombre d'octets de poids lus par token.**
- **Le cache KV** garde en mémoire les clés et valeurs de l'attention pour les tokens déjà
  lus : sans lui, chaque nouveau mot obligerait à relire tout le texte.

Les leviers s'en déduisent : pour le TTFT, raccourcir le prompt ; pour le TPOT, lire moins
d'octets (quantification, MoE) ou produire plusieurs tokens par lecture (décodage spéculatif).

## 3.2 Ce que dit la mesure (profileur de vLLM, `python -m rag.roofline`)

| Modèle | Prefill (ms/requête) | Calcul (% du pic) | Decode (ms/token) | Débit mémoire |
|---|---|---|---|---|
| Qwen2.5-7B dense, BF16 | 48,6 | 134 TFLOPS (43 %) | 12,5 | 1,13 To/s (73 %) |
| Qwen3.5-9B dense, BF16 | 62,9 | 110 TFLOPS (35 %) | 16,3 | 0,97 To/s |
| Qwen3.5-35B-A3B MoE, INT4 | 62,0 | 39 TFLOPS (13 %) | 12,5 (6,9 en service) | 0,35 To/s |

- Les denses se comportent comme prévu : prefill au-delà du point d'équilibre de l'A100
  (~450 FLOP par octet lu, contre un seuil de 201), decode près de la bande passante.
- **Le MoE fait exception, et c'est instructif.** Il n'active que 3 milliards de paramètres
  par token, mais son prefill n'est pas plus rapide que celui d'un 7B dense. Avec ~500 tokens
  répartis sur 8 experts parmi 256, chaque expert ne reçoit qu'une quinzaine de tokens :
  beaucoup de petites multiplications, presque tous les experts lus (≈ 21 Go), seulement 13 %
  du pic. S'y ajoutent ~40 ms passées hors du GPU (CPU, ordonnancement). Un MoE gagne au
  decode, pas au prefill.

## 3.3 La preuve par une autre architecture : T4 contre A100

Même binaire llama.cpp, mêmes poids (Qwen3.5-9B), même client :

| | A100 (1 555 Go/s) | T4 (320 Go/s) | Rapport |
|---|---|---|---|
| TPOT, Q4_K_M | 7,5 ms | 29,1 ms | 3,9× |
| TPOT, Q8_0 | 9,0 ms | 35,9 ms | 4,0× |
| Débit à 64 utilisateurs | 220 tok/s | 69 tok/s | 3,2× |
| F1 (Q4_K_M) | 59,7 | 60,1 | identique |

Le rapport des TPOT (≈ 4×) suit celui des bandes passantes (4,9×) : **le decode suit la
mémoire**, quelle que soit la génération du GPU. La qualité ne change pas : l'architecture
n'influe que sur la vitesse.

# 4. Phase 1 : explorer modèles, moteurs et briques du RAG

## 4.1 L'effet du moteur de service

**[Nathan]** transformers contre vLLM sur Qwen2.5-7B (decode 22,2 → 12,6 ms/token :
PagedAttention, *continuous batching*, CUDA graphs) ; vLLM, SGLang et llama.cpp sous charge
(figure `debit_charge.png`).

## 4.2 Choisir le modèle : MoE, denses, et le cas Qwen4

**[Nathan]** Qwen3.5-9B, 27B et 35B-A3B : pourquoi le MoE (F1 78,5, 6,9 ms/token).

**Qwen4-35B-A3B, une architecture atypique.** Demandé par le prof, Qwen4 n'existait qu'en un
seul format (pas de version dense ou plus petite). Ses 57 milliards de paramètres « nominaux »
se décomposent en un transformer MoE (comme Qwen3.5 : 40 couches dont 30 à attention linéaire,
256 experts) **et une table Engram de 20,5 milliards de paramètres** : une table de n-grammes
qu'on ne multiplie pas, on y **lit** quelques lignes par token, selon les mots qui précèdent.

Cela pose une vraie question de **partage mémoire CPU / GPU**. Dans llama.cpp, cette table
reste toujours côté CPU (comme la table d'embeddings) ; seules les lignes lues passent au GPU.
Ce qui compte, c'est donc **où elle vit côté CPU** :

| Qwen4 INT4, llama.cpp, A100 | Engram lue sur disque à la demande | Engram chargée en RAM |
|---|---|---|
| TTFT p50 / p95 | 899 / 1 695 ms | **242 / 316 ms** |
| TPOT p50 | 25,7 ms | **10,4 ms** |
| F1 | 68,2 | 68,2 |

Par défaut, llama.cpp ne charge pas les tables de plus de 4 Gio et lit leurs lignes sur le
disque, ici un stockage réseau. Forcer le chargement en RAM (`--lazy-mode off`) divise le TTFT
par 3,7, à réponses identiques. Le GPU, lui, ne voit que 31,5 Go de poids : la table est un
cas d'école de mémoire « hors GPU » qui coûte cher si on la place mal.

## 4.3 Les briques du RAG

**Recherche vectorielle (FAISS).** Sur nos 2 067 passages, une recherche exacte sur CPU prend
0,2 ms : le GPU n'apporte rien. Pour savoir quand il devient utile, on a monté jusqu'à un
million de vecteurs : la recherche exacte passe alors de 123 ms sur CPU à **5 ms sur GPU**.
L'index compressé IVF-PQ descend à 0,24 ms, mais perd 14 points de Recall@1 (0,686 → 0,548) :
il échange de la qualité contre de la vitesse, ce qui n'est pas rentable à notre échelle.
(cuVS, la bibliothèque GPU de NVIDIA, demande Python ≥ 3.12 : non testé.)

**[Nathan]** Top-k et cache de préfixe (B1), reranker (B3 : échec de bge-reranker, succès de
MiniLM), embedding (B4), décodage spéculatif MTP (B2).

# 5. Phase 2 : trois configurations par modèle, charge et profilage

## 5.1 Méthode

Pour chaque modèle : partir de la référence (k = 3), changer **un réglage à la fois**, garder
ceux qui gagnent, puis les combiner ; refuser toute config qui perd plus de 3 points de F1.
On retient trois configs : **pro-TTFT**, **pro-TPOT** et **mid** (meilleur bout en bout).

**[Nathan]** Les 26 configs de Qwen3.5 sur vLLM (palier de prefill entre k = 2 et k = 3, etc.).

## 5.2 Qwen4 sur llama.cpp

Série 1, un réglage à la fois (1 utilisateur, 195 questions) :

| Réglage | TTFT perçu | TPOT | F1 | Ce qu'on en comprend |
|---|---|---|---|---|
| Référence (3 passages) | 258 ms | 10,4 ms | 68,2 | |
| Reranker MiniLM, 20 candidats → 1 passage | **166 ms** | 10,4 ms | **69,5** | prompt 2× plus court, et le passage gardé est plus souvent le bon |
| 1 passage sans reranker | 145 ms | 10,2 ms | 60,5 | plus rapide encore, mais trop souvent le mauvais passage : refusé (garde-fou) |
| MTP, 3 tokens d'avance | 265 ms | **7,2 ms** | 68,6 | le modèle devine plusieurs mots, vérifiés en une passe |
| Flash attention coupée | 341 ms | 13,0 ms | 68,7 | elle vaut ~25 % sur les deux |
| Lot de prefill 1 024 au lieu de 512 | 214 ms | 10,4 ms | 68,4 | le prompt (~560 tokens) passe en un lot au lieu de deux |
| Cache KV en 8 bits | 261 ms | 10,6 ms | 68,5 | inutile : nos prompts sont courts, le cache est petit |

Configs retenues et tenue en charge :

| Config Qwen4 | Réglages | TTFT perçu | TPOT | Bout en bout | F1 | Débit 64 utilisateurs |
|---|---|---|---|---|---|---|
| référence | k = 3 | 258 ms | 10,4 ms | 340 ms | 68,2 | 188 tok/s |
| pro-TTFT | reranker → 1, lot 1 024 | **152 ms** | 10,4 ms | 233 ms | 69,5 | **327 tok/s** |
| pro-TPOT | MTP 3 | 265 ms | **7,2 ms** | 331 ms | 68,6 | 96 tok/s |
| mid | reranker → 1, MTP 2 | 162 ms | 7,7 ms | **221 ms** | 69,3 | 131 tok/s |

Ce qu'on en retient :

- **Le reranker est le levier du TTFT** : trier 20 candidats coûte 14 ms et fait gagner ~90 ms
  de prefill. Il améliore *aussi* la qualité. Moins de texte, mais le bon.
- **Le MTP est le levier du TPOT, mais seulement à faible charge.** À 64 utilisateurs, le GPU
  est déjà occupé à plein : vérifier les tokens devinés devient du calcul en plus, et le débit
  s'effondre (327 → 96 tok/s). Même constat sur Qwen3.5.
- **Le moteur compte autant que le modèle** : à 64 utilisateurs, vLLM sert 846 tok/s sur
  Qwen3.5 contre 218 pour llama.cpp *sur le même modèle*. llama.cpp est très bon pour un
  utilisateur, mais ne regroupe pas les requêtes aussi bien.

## 5.3 Tenue en charge, profilage, partage de la mémoire GPU

**[Nathan]** Tableau bilan 1 → 64 utilisateurs, profilage du MTP sous charge, carte des 40 Go.

# 6. Phase 3 : quantification maison et fine-tuning

## 6.1 Formats de poids téléchargés

**[Nathan]** BF16, FP8, GPTQ, AWQ sur Qwen3.5 ; FP8 sans gain sur Ampere.

## 6.2 Quantifier nous-mêmes : ce que fait vraiment l'INT4

**Quantifier n'est pas « couper des décimales ».** On remplace chaque poids 16 bits par un
entier sur 4 bits (16 valeurs possibles), avec une échelle partagée par petit bloc. Dans le
format Q4_K de llama.cpp, les poids sont groupés par blocs de 32, eux-mêmes regroupés par 8 ; chaque
bloc a son échelle et son minimum (~4,5 bits par poids ; 5,1 en moyenne sur le fichier,
quelques couches sensibles restant en 6 bits). Le modèle passe de 113 à 36 Go, et comme le
decode est limité par la mémoire, il écrit plus vite.

**L'arrondi peut être intelligent : l'imatrix.** Tous les poids ne se valent pas : ceux qui
multiplient de grosses entrées pèsent plus dans le résultat. On fait donc lire au modèle
d'origine (BF16) 400 prompts **de notre propre tâche** (SQuAD *train*, au format exact du
pipeline : `rag/calib.py`), et `llama-imatrix` mesure la taille moyenne des entrées de chaque
colonne de poids. `llama-quantize` choisit ensuite les échelles qui minimisent l'erreur
**pondérée** par cette importance. C'est de l'inférence, pas de l'entraînement : aucun poids
n'apprend.

| Qwen4, Q4_K_M (195 questions, k = 3) | F1 | EM | TPOT |
|---|---|---|---|
| Preset unsloth (calibré sur du texte générique) | 68,2 | 47,2 | 10,4 ms |
| **Maison, avec notre imatrix SQuAD** | **69,8** | **49,2** | 9,7 ms |
| Maison, arrondi naïf | 64,5 | 43,6 | 9,3 ms |

- **La calibration vaut 5 points de F1.** C'est elle, plus que le format, qui fait la qualité
  de l'INT4.
- Calibrer sur la tâche fait au moins aussi bien qu'un preset générique (+1,6 F1, dans la marge
  de 195 questions).
- La vitesse est la même pour les trois : même format, même taille.

**[Nathan]** Côté Qwen3.5 : W4A16 naïf contre GPTQ calibré sur les mêmes prompts (llm-compressor).
GPTQ est l'équivalent de l'imatrix, en plus poussé : après avoir arrondi une colonne de poids,
il corrige les suivantes pour compenser l'erreur.

**Ce qu'on comprend en croisant les deux modèles.** Sur Qwen3.5, l'arrondi naïf ne coûte
presque rien (F1 78,4 contre 79,5) ; sur Qwen4, il coûte 5 points. La différence : côté
Qwen3.5, seuls les experts ont été arrondis, l'attention est restée en BF16 ; notre Q4_K_M,
lui, arrondit tout, attention comprise. **L'attention est la partie fragile, les experts
encaissent bien l'INT4.** La calibration compte surtout quand on quantifie l'attention.

## 6.3 Fine-tuning LoRA : spécialiser sans tout réentraîner

**Le principe.** Réentraîner 35 milliards de poids est hors de portée. Avec **LoRA**, on gèle
tous les poids *W* et on ajoute, à côté de certaines matrices, deux petites matrices *A* et
*B* de rang 16 : la couche calcule *Wx + (α/r)·BAx*, et seules *A* et *B* apprennent
(11,3 millions de paramètres, 0,02 % du modèle). On les greffe sur **l'attention seulement**
(100 matrices) : on veut apprendre au modèle *où regarder dans le contexte* et *comment
répondre*, pas lui ajouter des connaissances (stockées dans les experts, qui restent gelés).

**Les données.** 1 000 questions de SQuAD *train*, au format exact du pipeline : le bon passage
mélangé à deux passages tirés au hasard, comme un top-3 FAISS. La perte n'est calculée que sur
les tokens de la réponse.

**Pourquoi pas QLoRA (modèle chargé en 4 bits pour économiser la mémoire).** Dans Qwen4, les
256 experts de chaque couche sont stockés en un seul tenseur 3D, que bitsandbytes ne sait pas
compresser : ~90 % des poids resteraient en BF16. On a donc fait du LoRA sur le modèle BF16,
réparti **à la main** : couches 0-19 sur un A100, 20-39 sur l'autre (32,7 et 32,6 Gio), la
table Engram (41 Go) en RAM.

**Ce que la mise au point nous a appris** (trois échecs avant le bon run, tous documentés) :

- la configuration de Qwen4 numérote ses couches à partir de 1 : notre règle « Engram en RAM »
  visait la mauvaise couche, et la table (38 Gio d'un bloc) partait sur le GPU ;
- pour la bibliothèque accelerate, placer un poids sur « cpu » veut dire *stocké en RAM mais
  calculé sur GPU* : elle le remplace par une coquille vide et le recopie à chaque passage. La
  bonne solution, reprise de transformers, est de ne pas placer la table du tout : la couche
  lui envoie elle-même les numéros de mots et récupère le résultat ;
- les modules logiciels du cluster vivent dans deux arborescences, et `module purge` n'en
  décharge qu'une : la quantification finale ne trouvait plus ses outils.

**La chaîne complète** tient dans un job de 1 h 08 sur le disque local du nœud : téléchargement
(5 min 30), entraînement (26 min, 1,6 s par question), fusion de *BA* dans les poids
d'origine, conversion au format GGUF, puis **notre INT4 avec notre imatrix**.

**Résultat** (195 questions de *validation*, issues d'articles absents de l'entraînement) :

| Qwen4, notre INT4 | F1 | EM | Réponse moyenne | Bout en bout |
|---|---|---|---|---|
| sans fine-tuning, k = 3 | 69,8 | 49,2 | 7,8 mots | 349 ms |
| **avec LoRA, k = 3** | **81,6** | **74,9** | **2,7 mots** | **291 ms** |
| avec LoRA, config mid | **82,7** | 77,4 | | **197 ms** |

- **Le gain vient surtout du format.** Le modèle répondait juste, mais en phrases (« The
  British East India Company was established in 1599. ») ; il a appris à donner l'extrait
  exact (« 1599 »). L'EM, qui exige le mot pour mot, gagne donc deux fois plus que le F1.
- Des réponses trois fois plus courtes, c'est aussi **moins de tokens à générer** : −58 ms de
  bout en bout. Le fine-tuning est ici une optimisation de latence autant que de qualité.
- **Ce n'est pas du par cœur** : les articles de test n'ont jamais été vus. C'est une
  spécialisation à la tâche.
- **Ce qu'on perd : l'abstention.** Les réponses à F1 nul passent de 20 à 27. Avant, quand la
  recherche ratait le bon passage, le modèle répondait « le contexte ne le dit pas » ; après,
  il donne toujours un extrait, parfois inventé (« Huguenot Memorial Bridge » pour une église).
  SQuAD v1.1 n'a que des questions dont la réponse est dans le texte : le modèle a désappris à
  se taire. Pour un vrai service, il faudrait ajouter des questions sans réponse (SQuAD 2.0).
- La courbe de perte, bruitée (moyenne sur 16 questions) et partie déjà basse, ne permettait
  pas de conclure : seule l'évaluation sur la validation tranche.

**[Nathan]** Fine-tuning de Qwen3.5 (fusion directe dans le modèle INT4, `--enable-lora`
incompatible avec Marlin, gain plus faible car Qwen3.5 était déjà concis, abstention).

## 6.4 Bilan A / B après la phase 3

| Modèle · moteur | Meilleure config + LoRA | F1 | EM | Bout en bout p50 | Matériel |
|---|---|---|---|---|---|
| Qwen4 · llama.cpp | mid (reranker → 1, MTP 2) | 82,7 | 77,4 | 197 ms | 1 A100 |
| **Qwen3.5 · vLLM** | large-rr5-k1 | **85,8** | **80,0** | **103 ms** | 1 A100 |

Qwen3.5 sur vLLM reste devant (+3,1 F1, environ 2× plus rapide). L'écart de vitesse vient
surtout du moteur (section 5.2), et celui de qualité du modèle. À un utilisateur, les deux
tiennent largement les cibles (TTFT p95 < 1 s, TPOT p95 < 50 ms). Sous charge, la différence
de moteur devient décisive : à 64 utilisateurs, Qwen4 sur llama.cpp dépasse les 50 ms de TPOT
(175 ms en pro-TTFT), Qwen3.5 sur vLLM reste en dessous (35,7 ms en mid).

# 7. Recommandation, limites, conclusion

**[à finaliser ensemble]**

**Recommandation.** Pour un assistant interactif sur une seule A100 : Qwen3.5-35B-A3B en INT4
(GPTQ calibré sur la tâche) dans vLLM, avec un reranker qui n'envoie qu'un passage, et un
adaptateur LoRA fusionné. Le MTP seulement si la charge reste faible.

**Ce que le projet nous a appris.**

1. **Mesurer avant d'optimiser.** Les intuitions se sont souvent révélées fausses : le MoE
   n'accélère pas le prefill, le cache de préfixe ne sert presque à rien dans un RAG, le cache
   KV en 8 bits n'apporte rien sur des prompts courts.
2. **Le premier levier du TTFT est d'envoyer moins de texte, mais le bon** (reranker) : il
   améliore à la fois la vitesse et la qualité, sur les deux modèles et les deux moteurs.
3. **L'INT4 bien fait ne coûte rien**, à condition de calibrer, surtout l'attention.
4. **Un petit fine-tuning change beaucoup le format** des réponses, et donc la latence, mais il
   apprend aussi les biais du jeu de données (ici : toujours répondre).

**Limites.** Un seul jeu de données, au corpus petit (2 067 passages) ; 195 questions de test
(un écart de 1 à 2 points de F1 est dans le bruit) ; versions logicielles bloquées par CUDA
12.8 (pas de TensorRT-LLM) ; Nsight Systems non abouti sur vLLM ; consommation électrique non
mesurée ; cuVS non testé.

# Annexe : reproduire

Toutes les commandes sont dans le `README.md` du dépôt. Exemples : `slurm/run_qwen4_configs.sh`
(phase 2, Qwen4), `slurm/quantize_qwen4.slurm` puis `slurm/run_qwen4_quant.sh` (quantification
maison), `slurm/finetune.slurm` puis `slurm/run_qwen4_lora.sh` (fine-tuning et mesure),
`python -m rag.configs <résultats.jsonl> --ref <tag>` (tableaux comparatifs).
