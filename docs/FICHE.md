# Fiche d'appropriation : la stack, brique par brique

But : pouvoir expliquer chaque choix au prof, sans notes. Pour chaque brique :
ce que c'est, pourquoi on l'a, le chiffre à retenir. Les détails sont dans
[JOURNAL.md](JOURNAL.md).

## 0. Le sujet en une phrase

On ne construit pas une appli : on prend un RAG simple et on **mesure puis optimise la
partie GPU**. Le prof veut surtout que le **premier mot arrive vite** pour un utilisateur
(le TTFT), sans perdre en qualité.

Besoin fixé au départ : assistant questions-réponses, TTFT p95 < 1 s, TPOT p95 < 50 ms,
de 1 à 64 utilisateurs, qualité égale ou meilleure.

## 1. Le trajet d'une question

```
question
  │ 1. EMBEDDING   bge-small (GPU)      question → vecteur de 384 nombres      ~9 ms
  │ 2. RECHERCHE   FAISS (CPU)          les 3 paragraphes les plus proches     ~0,2 ms
  │ (2 bis. RERANKER, optionnel (GPU)   reclasse N candidats, garde les meilleurs)
  │ 3. PROMPT      consigne + 3 passages + question                            ~560 tokens
  │ 4. PREFILL     le LLM lit tout le prompt d'un coup           → 1er mot   (= TTFT)
  │ 5. DECODE      le LLM écrit un token à la fois                           (= TPOT par token)
  ▼
réponse courte
```

Tout tourne sur **une A100 40 Go** du supercalculateur FT3 (CESGA). Le LLM est servi par
un serveur (vLLM, SGLang ou llama.cpp) ; le pipeline lui parle en HTTP en local.

## 2. Les données : SQuAD

- **SQuAD v1.1** : des questions posées sur des paragraphes Wikipédia, avec la réponse.
- **Corpus** : les 2 067 paragraphes uniques de la partie validation (48 articles).
  Un paragraphe = un **passage**.
- **Questions** : 200 tirées au hasard avec une graine fixe ; 5 d'échauffement, **195 mesurées**.
  Toujours les mêmes pour toutes les variantes : c'est ce qui rend les comparaisons justes.
- Pourquoi SQuAD : pour chaque question on connaît **le bon paragraphe** (on mesure la
  recherche) et **la bonne réponse** (on mesure la génération). Tout est automatique.
- Limite à assumer : petit corpus, et 48 articles seulement, donc beaucoup de paragraphes
  proches les uns des autres (même article = même sujet).

## 3. Les métriques

| Métrique | Ce qu'elle mesure | Phrase à dire |
|---|---|---|
| **TTFT** (Time To First Token) | temps avant le 1er mot | « Dominé par le prefill, donc par la longueur du prompt. » |
| **TTFT perçu** | embedding + recherche + reranker + TTFT du serveur | « Ce que l'utilisateur attend vraiment. » |
| **TPOT** (Time Per Output Token) | temps par mot généré ensuite | « Dominé par la lecture des poids en mémoire. » |
| **Débit** | tokens générés par seconde, tous utilisateurs confondus | « Ce qui compte sous charge. » |
| **p50 / p95** | médiane / 95 % des requêtes en dessous | « p95 = le pire cas courant, c'est ce que vise le besoin. » |
| **Recall@k** | le bon paragraphe est-il dans les k passages envoyés ? | « Si le bon passage n'est pas dans le prompt, le LLM ne peut pas répondre. » |
| **EM / F1** | réponse exacte / mots en commun avec la bonne réponse | « EM est sévère ; F1 tolère les reformulations. » |

## 4. Les briques, une par une

### Embedding : bge-small-en-v1.5
- **C'est quoi** : un petit réseau qui transforme un texte en vecteur (384 nombres).
  Deux textes de même sens donnent des vecteurs proches.
- **Où** : sur le GPU (même A100 que le LLM), en FP16, dans le processus du pipeline.
  Les 2 067 passages sont encodés **une seule fois** au démarrage ; à chaque question on
  n'encode que la question.
- **Chiffre** : ~9 ms seul, **13 à 19 ms à côté de vLLM** (ils se partagent le GPU).
- **Pourquoi bge-small** : rapide et bon sur ce genre de tâche. Des versions plus grosses
  (base, large) sont testées par le collègue (lot B4).

### Recherche : FAISS
- **C'est quoi** : une bibliothèque qui trouve les vecteurs les plus proches d'un vecteur donné.
- **Index Flat** = recherche exacte (compare à tous). **IVF-PQ** = approchée (compresse et ne
  regarde qu'une partie), beaucoup plus rapide sur de gros corpus mais moins précise.
- **Où** : sur le **CPU**. Avec 2 000 vecteurs, ça prend 0,2 ms : le GPU n'apporte rien.
- **Chiffres** (test d'échelle) : à **1 million** de vecteurs, Flat passe de **123 ms (CPU) à
  5 ms (GPU)**. IVF-PQ est très rapide partout mais perd **14 points de Recall@1**.
- **Message** : le GPU devient utile pour la recherche seulement sur de gros corpus.

### Reranker
- **C'est quoi** : une 2e étape de tri. FAISS compare question et passage **séparément**
  (deux vecteurs) : rapide mais approximatif. Le reranker lit **la question et le passage
  ensemble** et donne un score de pertinence : plus juste, mais un passage du modèle par
  candidat.
- **Schéma** : FAISS ramène N candidats (10, 20, 50), le reranker les trie, on garde les k premiers.
- **Où** : GPU, FP16, dans le pipeline (`rag/reranker.py`).
- **Pourquoi c'est lié au TTFT** : seul, il **ajoute** du temps (~20 ms mesurés avec
  bge-reranker sur 20 candidats). Son intérêt : mieux classer pour **envoyer 1 passage au lieu
  de 3**, donc un prompt plus court, donc un prefill plus court. Il est rentable si son coût
  est inférieur au prefill économisé (25 à 40 ms) **et** si la qualité tient.
- **Ce qu'on a vu** :
  - bge-reranker-base **dégrade** le Recall@3 (0,87 → ~0,65). Vérifié de plusieurs façons
    (FP32, CPU, appel direct) ; cause exacte non trouvée. On l'assume.
  - ms-marco-MiniLM l'**améliore** (0,87 → 0,91) sur les mêmes données.
  - Qwen3-Reranker (demandé par le prof). Principe : un petit LLM Qwen3 répond « yes/no »
    à « ce passage répond-il à la question ? » ; le score est la probabilité du « yes ».
- **Test sur les 20 candidats FAISS** (200 questions) :

  | Reranker | Recall@1 | Recall@3 | Temps pour 20 candidats |
  |---|---|---|---|
  | FAISS seul | 0,71 | 0,87 | 0 |
  | MiniLM (22M) | 0,85 | 0,915 | 16 ms |
  | Qwen3-Reranker-0.6B | 0,85 | 0,93 | 124 ms |
  | Qwen3-Reranker-4B | 0,88 | 0,935 | 495 ms |

  Avec un reranker, 1 passage suffit (Recall@1 0,85 ≈ Recall@3 de FAISS). MiniLM coûte
  16 ms pour 25 à 40 ms de prefill gagnés : **rentable**. Qwen est le plus précis mais
  coûte plus que ce qu'il fait gagner : **trop lourd pour le TTFT**.
- **À ne pas dire** : « les questions n'étaient pas pertinentes ». Les questions sont de vraies
  questions SQuAD. Le problème vient des candidats très proches (même article) et du modèle choisi.

### Prompt
- Une consigne système (en anglais) + les 3 passages + la question → ~560 tokens.
- On demande une réponse courte (format SQuAD), 32 tokens max.
- Plus de passages = meilleur Recall mais prompt plus long = TTFT plus long.

### Le LLM : prefill et decode

| | Prefill | Decode |
|---|---|---|
| Ce qu'il fait | lit les ~560 tokens du prompt **en parallèle** | écrit **1 token à la fois** |
| Limité par | le **calcul** (compute-bound) | la **bande passante mémoire** (memory-bound) |
| Donne | le TTFT | le TPOT |
| Pourquoi | beaucoup de calculs par octet de poids lu | pour 1 token, il faut relire **tous** les poids |

- **KV cache** : pendant le prefill, le modèle garde en mémoire GPU un résumé de chaque token
  du prompt. Le decode le relit au lieu de tout recalculer.
- **Roofline** : graphique qui dit si un calcul est limité par le calcul ou par la mémoire,
  selon son **intensité arithmétique** (opérations par octet lu). A100 : 312 TFLOPS BF16,
  1,55 To/s.
  - 7B prefill : 462 FLOP/octet, **43 % du pic de calcul** → compute-bound.
  - 7B decode : 0,9 FLOP/octet, **1,13 To/s sur 1,55** → memory-bound.

### Les modèles
- **Qwen3.5-35B-A3B** (modèle principal) : **MoE** (Mixture of Experts). 256 « experts »
  (petits réseaux) par couche, un routeur en choisit **8 par token**. 35 milliards de
  paramètres au total, **~3 milliards actifs** par token.
  - 72 Go en BF16 : trop gros pour 40 Go → servi en **INT4 (GPTQ), 21 Go, 1 GPU**, ou en
    **FP8 sur 2 GPU**.
  - C'est aussi un modèle **hybride** : une partie des couches utilise une attention
    « linéaire » (moins chère), les autres une attention classique.
- **Qwen3.5-9B et 27B** (denses) : même génération que le MoE. Si le MoE gagne, c'est grâce
  à l'architecture, pas parce qu'il est plus récent.
- **Qwen2.5-7B** : la **baseline**. Même modèle dans transformers (naïf) et dans vLLM :
  l'écart mesure **l'effet du moteur seul**.
- **Qwen4** : demandé par le prof (voir § 5).

### Les moteurs de service

| Moteur | Idée | Ce qu'on a vu |
|---|---|---|
| **transformers** | bibliothèque de base, une requête à la fois | la référence naïve |
| **vLLM** | PagedAttention (KV cache par pages, pas de gaspillage) + batching continu | TPOT du 7B ÷ 1,8 ; accepte tout le monde sous charge |
| **SGLang** | proche de vLLM, ordonnancement différent | TPOT plus bas sous charge, mais fait **attendre** les requêtes (TTFT p50 4,3 s à 64 utilisateurs) |
| **llama.cpp** | C++, format GGUF, pensé pour un utilisateur / petit matériel | MoE : TTFT ~206 ms, TPOT 7,6 ms ; c'est lui qu'on utilise sur T4 et pour Qwen4 |

- **Batching continu** : le serveur regroupe les requêtes de plusieurs utilisateurs dans un
  même passage sur le GPU, et en ajoute de nouvelles à chaque pas. C'est ce qui fait monter
  le débit sous charge.

### La quantification
- **C'est quoi** : stocker les poids sur moins de bits. BF16 = 16 bits, FP8/INT8 = 8,
  INT4 = 4. Moins d'octets à lire → decode plus rapide, modèle plus petit.
- **GPTQ** (vLLM) et **Q4_K_M / Q8_0** (llama.cpp) sont des méthodes de quantification.
- **A100 = architecture Ampere** : INT8 et BF16 natifs, **pas de FP8 natif** (le FP8 marche
  mais sans accélération matérielle).
- **Chiffre** (9B, llama.cpp, 1 utilisateur) : TPOT 13,6 (BF16) → 9,0 (8 bits) → 7,5 ms (4 bits).
  Sous charge c'est l'inverse : il faut « déquantifier » les poids, ce qui coûte du calcul.

## 5. Les résultats à connaître par cœur

**À 1 utilisateur** (195 questions) :

| | 7B transformers | 7B vLLM | MoE INT4 | MoE FP8 2 GPU |
|---|---|---|---|---|
| TTFT p50 | 54 ms | 51 ms | 100 ms | 115 ms |
| TPOT p50 | 22,2 ms | 12,6 ms | 6,9 ms | 6,2 ms |
| F1 | 74,5 | 73,9 | 78,1 | 78,3 |

**Pourquoi le MoE décode vite mais a un prefill lent** (question quasi sûre) :
- **Decode** : 1 token n'active que 8 experts sur 256 → on lit peu de poids → TPOT 6,9 ms.
- **Prefill** : 560 tokens activent **presque tous les experts** → il faut lire quasiment
  tous les poids, et chaque expert ne reçoit qu'une poignée de tokens (~16) → petites
  multiplications de matrices + déquantification INT4 → le GPU n'atteint que **12,6 % de son
  pic** (contre 43 % pour le 7B).
- En plus, ~**40 ms hors GPU** : le serveur annonce 100 ms de TTFT, mais les calculs GPU n'en
  font que 62. Nsight Systems devait montrer où partent ces 40 ms, mais vLLM se fige sous
  l'outil sur FT3 (2 essais) : on l'écrit en limite.

**Sous charge** (1 → 64 utilisateurs) : les trois variantes **convergent** dès 16
utilisateurs (~850-920 tok/s à 64). Avec beaucoup d'utilisateurs, le batch active tous les
experts de toute façon : l'avantage du MoE disparaît. TPOT < 50 ms jusqu'à 32 utilisateurs.

**MoE contre denses de même génération** : le MoE est le plus rapide et le meilleur
(F1 78 contre 76 pour le 27B) ; face au 27B il tient **4× plus de débit** sous charge.

**Synthèse TTFT (ce que voit l'utilisateur avant le 1er mot)** :

| Variante | TTFT perçu p50 | F1 |
|---|---|---|
| 7B transformers (baseline) | 62 ms | 74,5 |
| 7B vLLM | 68 ms | 73,9 |
| 7B vLLM, 5 passages | 90 ms | 77,4 |
| MoE vLLM, 3 passages | 112 ms | 78,5 |
| MoE vLLM, 1 passage | 69 ms | 68,2 |
| llama.cpp MoE | 215 ms | |
| Qwen4 (table en RAM) | 252 ms | 68,2 |
| T4, 9B 4 bits | 617 ms | |

- Message honnête : **à 1 utilisateur, le petit modèle dense a le 1er mot le plus rapide**.
  Le MoE gagne en qualité et en vitesse d'écriture (TPOT), pas en TTFT.
- Tout est **largement sous 1 s** : le besoin est tenu partout, même sur T4.

**Top-k (nombre de passages)**, MoE :

| k | Recall@k | TTFT | F1 |
|---|---|---|---|
| 1 | 0,71 | 55 ms | 68 |
| 3 | 0,87 | 98 ms | 78 |
| 5 | 0,91 | 99 ms | 80 |
| 10 | 0,92 | 126 ms | 80 |

Sur le 7B, le TTFT croît presque linéairement avec k (28 → 52 → 74 → 141 ms).

**Cache de préfixe** : réutiliser le KV cache d'un début de prompt déjà vu.
- Gain mesuré sur le 7B : **1 à 4 ms** seulement. Dans un RAG, seule la consigne système est
  commune ; les passages changent à chaque question.
- vLLM le **désactive** pour les modèles hybrides comme Qwen3.5 (impossible de le mesurer sur le MoE).

**Speculative decoding (MTP)** : le modèle devine plusieurs tokens d'avance, puis les vérifie
d'un coup.
- TPOT 6,9 → 4,5 ms, mais TTFT +7 à 11 ms, et débit sous charge en baisse (846 → 590 tok/s).
- Bon pour 1 utilisateur, mauvais sous charge, et il **n'aide pas le TTFT**.

**Qwen4 : pourquoi il pèse lourd** :
- Il a une énorme **table « Engram »** (des embeddings par couche) en plus des poids
  classiques. llama.cpp la garde **sur le CPU** (en mémoire vive), pas sur le GPU.
- Par défaut, llama.cpp lit les tables de plus de 4 Gio **depuis le disque à la demande** :
  TTFT **899 ms**. En forçant le chargement en RAM : **242 ms**.
- F1 plus bas (68) parce qu'il répond par des phrases complètes, pas par l'extrait court attendu.

**T4 contre A100** (9B, llama.cpp) :
- T4 : 320 Go/s de bande passante, 5× moins que l'A100 → TPOT **29 ms contre 7,5 ms**.
- TTFT pipeline ~608 ms contre ~200 ms, même qualité.
- Ça confirme que le decode dépend de la bande passante.

## 6. Questions probables du prof

- **« Pourquoi le TTFT dépend-il de la longueur du prompt ? »** Le prefill traite tous les
  tokens du prompt ; plus il y en a, plus il y a de calcul. C'est la partie compute-bound.
- **« Pourquoi le MoE a un prefill 2× plus lent qu'un 7B ? »** Voir § 5 : tous les experts
  sont touchés, petites matrices, déquantification, 12,6 % du pic. Plus ~40 ms hors GPU (CPU
  entre les kernels, ordonnancement : non détaillé, l'outil de traçage n'a pas pu s'attacher).
- **« Le reranker, il tourne sur quoi ? Il sert à quoi ? »** Sur le GPU, dans le pipeline. Il
  reclasse les N candidats de FAISS. Pour le TTFT, il ne vaut le coup que s'il permet
  d'envoyer moins de passages. MiniLM l'est (16 ms) ; Qwen3, plus précis, coûte trop (124 ms).
- **« Pourquoi FAISS sur CPU ? »** 2 000 vecteurs = 0,2 ms ; le GPU n'apporte rien à cette taille.
  On a montré qu'à 1 M vecteurs il passe de 123 à 5 ms.
- **« Comment vous savez que vos mesures sont fiables ? »** Échauffement, mêmes questions et
  même graine partout, 3 runs par palier sous charge (écart souvent < 2 %), médianes et p95.
- **« Pourquoi le 7B dans transformers ? »** C'est la référence naïve ; le même modèle dans
  vLLM isole l'effet du moteur.
- **« Pourquoi Qwen3.5 9B et 27B ? »** Même génération que le MoE : on compare des
  architectures, pas des années.
- **« Le cache de préfixe ne sert à rien alors ? »** Pas dans un RAG à questions uniques. Il
  servirait si beaucoup de requêtes partageaient un long début (longue consigne, même document).
- **« Quelle config vous recommandez ? »** Pour le 1er mot le plus rapide avec une bonne
  qualité : 7B vLLM avec 5 passages (90 ms, F1 77). Pour la meilleure qualité et la meilleure
  fluidité : le MoE INT4 avec 3 passages (112 ms, F1 78,5). Les deux sont très loin de la limite de 1 s.
- **« Dense, MoE : c'est quoi la différence ? »** Un dense utilise **tous** ses poids à chaque
  token (le 7B : ses 7 milliards). Un MoE n'en active qu'une partie, choisie par un routeur :
  35B-A3B = 35 milliards au total, **3 milliards actifs** (8 experts sur 256). Capacité d'un gros
  modèle pour le calcul d'un petit, mais il faut stocker tous les experts en mémoire.
  (Engram, c'est autre chose : la table propre à Qwen4, ni le 7B ni le MoE n'en ont.)
- **« Moins de contexte, ça accélère l'écriture (TPOT) ? »** Presque pas. À chaque token, le GPU
  relit surtout les poids (~15 Go pour le 7B) ; le KV cache du contexte pèse < 100 Mo (< 1 %).
  Mesuré : de 1 à 10 passages, TTFT × 5, TPOT + 3 à 5 % (7B : 12,4 → 12,8 ms). Le contexte
  joue sur le TTFT et sur la qualité, pas sur le TPOT. Et un contexte peu pertinent ne ralentit
  pas le modèle : le calcul par token est fixe ; il le fait juste se tromper plus.
- **« Pourquoi le MoE écrit plus vite que le 7B ? »** Il relit moins d'octets par token :
  ~3 Md de paramètres actifs, en INT4, soit ~4,4 Go, contre ~14 Go pour le 7B en BF16. **Biais à
  avouer** : le 7B est en BF16 et le MoE en INT4, une partie de l'écart vient donc de la
  quantification (un 7B INT4 lirait ~5 Go). Le lot B5 (7B INT4 dans vLLM) sépare les deux effets.

- **« FP16 ou BF16, quelle différence ? »** Les deux font 16 bits. FP16 : 5 bits d'exposant,
  10 de mantisse, plus précis mais déborde au-delà de 65 504. BF16 : 8 bits d'exposant comme
  FP32, 7 de mantisse, énorme plage, moins précis. Les LLM sont en BF16 (pas de débordement
  dans les activations) ; FP16 pour les petits modèles (embedding, reranker) et sur le T4,
  qui ne gère pas BF16. Même vitesse sur l'A100.
- **« MTP 1, c'est comme pas de MTP ? »** Non. MTP N = le modèle devine N tokens d'avance
  avec une petite tête, et les vérifie au passage suivant : jusqu'à N + 1 tokens par passage.
  Vérifier un token de plus est presque gratuit (le décodage est limité par la lecture des
  poids). Qwen3.5 : TPOT 6,9 → 5,9 (MTP 1) → 4,5 ms (MTP 3). Qwen4 : 10,4 → 7,8 (MTP 2) →
  7,2 ms (MTP 3). Coûts : TTFT un peu plus long, et débit en baisse sous charge (tokens
  refusés = calcul perdu).
- **« Pourquoi télécharger Qwen4 en BF16 pour quantifier ? »** On quantifie à partir des poids
  d'origine. Le preset (UD-Q4_K_M) est déjà arrondi : requantifier du 4 bits en 4 bits ne
  ferait qu'ajouter des erreurs.

## 7. Ce qu'on ne sait pas (et comment le dire)

- **Pourquoi bge-reranker-base dégrade** : « Vérifié en FP32, sur CPU, en appel direct :
  même résultat. Cause non trouvée ; un autre reranker améliore sur les mêmes données, donc on
  a changé de modèle. »
- **Les ~40 ms hors GPU du MoE** : « On les a mesurées (100 ms servis contre 62 ms de calcul
  GPU), mais Nsight n'a pas pu s'attacher à vLLM sur FT3 : le détail reste à faire. »
- **L'énergie** : non mesurée, faute de temps.
- **Généralisation** : un seul jeu de données, petit corpus ; à 1 M documents la recherche et
  le reranker pèseraient plus.

## 8. Glossaire express

- **Token** : morceau de mot (~0,75 mot en anglais).
- **FP16 / BF16** : nombres à virgule sur 16 bits ; BF16 garde plus de plage, moins de précision.
- **Kernel** : une fonction exécutée sur le GPU (une multiplication de matrices, une normalisation…).
- **CUDA graph** : enregistrement d'une suite de kernels pour la rejouer sans surcoût CPU.
- **Tensor parallelism (TP=2)** : couper chaque couche en deux, sur deux GPU.
- **SLURM** : le gestionnaire de files d'attente de FT3 ; un « job » = une expérience.
- **Nsight Systems** : outil NVIDIA qui trace sur une frise ce que font le CPU et le GPU.
