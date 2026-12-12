# transcribeVoice2Text

Transcription d'audio en français avec `faster-whisper`, avec diarisation facultative par `pyannote.audio`.

Whisper reconnaît les mots. Pyannote repère les tours de parole et regroupe les voix sous des étiquettes comme `SPEAKER_00` ; il ne transcrit pas et ne connaît pas les vrais noms. En mode interactif, le script permet de remplacer ces étiquettes par des noms saisis par l'utilisateur.

## Environnement

Configuration utilisée : Ubuntu, Python 3.14, NVIDIA GeForce GTX 1070 (8 Go), PyTorch CUDA 12.6. `requirements.txt` épingle les dépendances de cet environnement et utilise les roues CUDA 12.6, compatibles avec cette carte. Pour limiter l'utilisation mémoire, utiliser Whisper `medium` avec `--compute int8_float32`.

`ffmpeg` est requis. Pour pyannote, le script convertit temporairement l'audio en WAV mono 16 kHz. Whisper continue de lire le fichier original.

## Installation

Installer d'abord `ffmpeg`, puis créer l'environnement :

```bash
sudo apt install ffmpeg
python3.14 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Les modèles téléchargés sont conservés dans le dossier `hf-cache`.

## Autoriser l'accès au modèle pyannote

Pour utiliser `--diarize` :

1. Accepter les conditions de [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Créer un jeton Hugging Face avec accès en lecture.
3. Le rendre disponible sous le nom de variable d'environnement `HF_TOKEN_READ`.

Pour le définir de façon interactive dans le terminal courant sans afficher sa valeur :

```bash
read -rsp "Jeton Hugging Face : " HF_TOKEN_READ; printf '\n'; export HF_TOKEN_READ
```

Le script lit `HF_TOKEN_READ` en priorité. Il accepte aussi `HF_TOKEN` et `HUGGINGFACE_HUB_TOKEN`. Ne jamais ajouter le jeton à ce dépôt.

## Utilisation

Transcrire en TXT :

```bash
python transcrire.py enregistrement.mp3 --device cuda --compute int8_float32 --model medium
```

Transcrire et ajouter les locuteurs :

```bash
python transcrire.py enregistrement.mp3 --diarize --device cuda --compute int8_float32 --model medium
```

Après l'analyse pyannote, le script demande un nom d'affichage pour chaque locuteur. Appuyer sur Entrée conserve l'étiquette `SPEAKER_XX`. En mode non interactif, aucune question n'est posée.

Les segments consécutifs attribués au même locuteur sont fusionnés dans le fichier de sortie. L'association actuelle donne à chaque segment Whisper l'étiquette du locuteur dont l'intervalle le recouvre le plus. Elle ne coupe pas un segment Whisper qui traverserait un changement de voix.

Options utiles :

- `--format txt` ou `--format srt` (`txt` par défaut)
- `--output chemin` pour choisir le fichier de sortie
- `--num-speakers N` si le nombre de locuteurs est connu
- `--beam N` pour régler le beam size de Whisper
- `--vad True` ou `--vad False` pour activer/désactiver le filtre VAD

## Essai rapide

`extrait_test_2min.mp3` est un extrait de deux minutes du début de `Lire les classiques aujourdhui.mp3`. Pour le tester :

```bash
python transcrire.py extrait_test_2min.mp3 --diarize --device cuda --compute int8_float32 --model medium
```

La sortie sera `extrait_test_2min.txt`. Les lignes `[Whisper ...]` sont des aperçus de transcription affichés pendant le traitement ; les noms de locuteurs sont écrits dans le fichier final après l'analyse pyannote.
