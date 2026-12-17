#!/bin/bash
# Environnement de fine-tuning (venv séparé de rag_venv).
# Pourquoi un second venv : charger Qwen4 demande transformers >= 5.26, qui exige
# Python >= 3.11. rag_venv est en Python 3.10 (module python/3.10.8) et un venv garde la
# version de Python qui l'a créé : on ne peut pas le « mettre à jour » vers 3.11. FT3
# fournit un module python/3.14.0 (derrière spack/system) : on crée un nouveau venv avec.
# Il est sur le scratch Lustre ($LUSTRE) car le Store est presque à sa limite en nombre
# de fichiers (300k) et torch + transformers en ajoutent plusieurs dizaines de milliers.
#
# Utilisation (nœud de login) : bash slurm/setup_ft_env.sh
# Puis, dans un job : module load spack/system python/3.14.0 && source $LUSTRE/ft_venv/bin/activate
set -e
module load spack/system python/3.14.0
python3.14 -m venv "$LUSTRE/ft_venv"
source "$LUSTRE/ft_venv/bin/activate"
pip install --upgrade pip
# peft : LoRA (on n'entraîne que de petites matrices ajoutées) ;
# bitsandbytes : chargement du modèle en 4 bits pour l'entraînement (QLoRA), car Qwen4
# en BF16 (70 Go + 41 Go d'Engram) ne tient pas sur une A100 de 40 Go.
pip install torch==2.10.0 transformers peft bitsandbytes accelerate datasets
python -c "import sys, torch, transformers, peft, bitsandbytes; print(sys.version.split()[0], torch.__version__, transformers.__version__, peft.__version__, bitsandbytes.__version__)"
