#!/usr/bin/env python3
import os
import gc
os.environ.setdefault("HF_HUB_CACHE", "/dataSSD/whisper_project/hf-cache")

from faster_whisper import WhisperModel
import sys
import re
import argparse
import subprocess
import tempfile


def detect_device(preferred=None):
    if preferred:
        return preferred
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def format_timestamp(seconds: float) -> str:
    ms = int((seconds - int(seconds)) * 1000)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_args():
    p = argparse.ArgumentParser(description="Transcrire un fichier audio avec faster-whisper")
    p.add_argument("audio", help="Fichier audio à transcrire")
    p.add_argument("--model", default="large-v3", help="Taille du modèle")
    p.add_argument("--device", default=None, help="Device: cuda/mps/cpu (autodetect si omis)")
    p.add_argument("--compute", default="int8", help="Compute type pour faster-whisper")
    p.add_argument("--beam", type=int, default=5, help="Beam size pour la transcription")
    p.add_argument("--vad", choices=["True", "False"], default="True", help="Activer le VAD filter")
    p.add_argument("--format", choices=["txt", "srt"], default="txt", help="Format de sortie")
    p.add_argument("--output", default=None, help="Chemin du fichier de sortie")
    p.add_argument("--diarize", action="store_true", help="Identifier les changements de locuteur avec pyannote.audio")
    p.add_argument("--num-speakers", type=int, default=None, help="Nombre de locuteurs connu (facultatif)")
    return p.parse_args()


def diarize_audio(audio_file, device, num_speakers=None):
    """Retourne les tours de parole pyannote sous la forme [(début, fin, locuteur)]."""
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "La diarisation nécessite pyannote.audio et PyTorch. "
            "Installez pyannote.audio dans l'environnement Python utilisé."
        ) from exc

    token = (
        os.environ.get("HF_TOKEN_READ")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    )
    if not token:
        raise RuntimeError(
            "Définissez HF_TOKEN avec un jeton Hugging Face autorisé à accéder au modèle. "
            "Il faut aussi accepter les conditions de pyannote/speaker-diarization-community-1."
        )

    print("Chargement du modèle pyannote/speaker-diarization-community-1...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1", token=token
    )
    if device == "cuda" and torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    options = {"num_speakers": num_speakers} if num_speakers else {}
    with tempfile.TemporaryDirectory(prefix="pyannote-audio-") as temp_dir:
        diarization_audio = os.path.join(temp_dir, "audio_16khz_mono.wav")
        print("Préparation de l'audio pour pyannote (WAV mono, 16 kHz)...")
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-y", "-i", audio_file, "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", diarization_audio,
            ],
            check=True,
        )

        print("Analyse des locuteurs en cours...")
        result = pipeline(diarization_audio, **options)
        # La diarisation exclusive évite les chevauchements et facilite
        # l'association avec les segments horodatés de Whisper.
        annotation = getattr(result, "exclusive_speaker_diarization", None)
        if annotation is None:
            annotation = getattr(result, "speaker_diarization", result)

        turns = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            turns.append((float(turn.start), float(turn.end), str(speaker)))
    return turns


def speaker_for_segment(segment, turns):
    """Choisit le locuteur qui recouvre le plus le segment Whisper."""
    best_speaker = None
    best_overlap = 0.0
    for start, end, speaker in turns:
        overlap = max(0.0, min(segment.end, end) - max(segment.start, start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = speaker
    return best_speaker or "LOCUTEUR_INCONNU"


def ask_speaker_names(turns):
    """Demande des noms d'affichage pour les locuteurs si stdin est interactif."""
    if not sys.stdin.isatty():
        return {}

    speakers = sorted({speaker for _, _, speaker in turns})
    names = {}
    if speakers:
        print("\nNoms des locuteurs (Entrée conserve l'étiquette pyannote) :")
    for speaker in speakers:
        try:
            name = input(f"{speaker} : ").strip()
        except EOFError:
            break
        if name:
            names[speaker] = name
    return names


def build_output_rows(segments, turns, diarize):
    """Fusionne les segments Whisper consécutifs attribués au même locuteur."""
    if not diarize:
        for segment in segments:
            yield None, segment.start, segment.end, segment.text.strip()
        return

    rows = []
    for segment in segments:
        speaker = speaker_for_segment(segment, turns)
        text = segment.text.strip()
        if rows and rows[-1][0] == speaker:
            rows[-1][2] = segment.end
            rows[-1][3] = f"{rows[-1][3]} {text}".strip()
        else:
            rows.append([speaker, segment.start, segment.end, text])
    yield from rows


def main():
    args = parse_args()
    AUDIO_FILE = args.audio
    if not os.path.exists(AUDIO_FILE):
        print(f"Erreur : {AUDIO_FILE} introuvable")
        sys.exit(1)

    OUTPUT = args.output or (os.path.splitext(AUDIO_FILE)[0] + (".srt" if args.format == "srt" else ".txt"))
    DEVICE = detect_device(args.device)

    print(f"Chargement du modèle {args.model} sur {DEVICE} ({args.compute})...")
    model = WhisperModel(args.model, device=DEVICE, compute_type=args.compute)

    print("Transcription en cours...")
    segments, info = model.transcribe(
        AUDIO_FILE,
        language="fr",
        beam_size=args.beam,
        vad_filter=(args.vad == "True"),
    )
    speaker_turns = []
    if args.diarize:
        # Garder les segments pour pouvoir les associer aux tours pyannote,
        # tout en affichant la transcription dès que Whisper produit un segment.
        collected_segments = []
        for i, segment in enumerate(segments, 1):
            collected_segments.append(segment)
            print(f"[Whisper {i}] {segment.text[:80]}...", flush=True)
        segments = collected_segments
        # Whisper et pyannote ne tiennent pas ensemble sur 8 Go de VRAM :
        # libérer le modèle Whisper avant de charger pyannote.
        del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            speaker_turns = diarize_audio(AUDIO_FILE, DEVICE, args.num_speakers)
        except Exception as exc:
            print(f"Erreur pendant la diarisation : {exc}", file=sys.stderr)
            sys.exit(1)

    speaker_names = ask_speaker_names(speaker_turns) if args.diarize else {}
    rows = build_output_rows(segments, speaker_turns, args.diarize)

    if args.format == "txt":
        with open(OUTPUT, "w", encoding="utf-8") as f_txt:
            for i, (speaker, start, end, text) in enumerate(rows, 1):
                speaker = speaker_names.get(speaker, speaker)
                labeled = f"[{speaker}] {text}" if args.diarize else text
                f_txt.write(labeled + ("\n\n" if args.diarize else "\n"))
                f_txt.flush()
                print(f"[Bloc {i}] {labeled[:80]}...")
    else:  # srt
        with open(OUTPUT, "w", encoding="utf-8") as f_srt:
            for i, (speaker, start, end, text) in enumerate(rows, 1):
                if start is None or end is None:
                    # fallback: use info or skip timestamp
                    start_ts = "00:00:00,000"
                    end_ts = "00:00:00,000"
                else:
                    start_ts = format_timestamp(start)
                    end_ts = format_timestamp(end)
                speaker = speaker_names.get(speaker, speaker)
                labeled = f"[{speaker}] {text}" if args.diarize else text
                f_srt.write(f"{i}\n{start_ts} --> {end_ts}\n{labeled}\n\n")
                f_srt.flush()
                print(f"[Bloc {i}] {labeled[:80]}...")

    print("Transcription terminée !")
    print(f"Fichier de sortie : {OUTPUT}")


if __name__ == "__main__":
    main()

