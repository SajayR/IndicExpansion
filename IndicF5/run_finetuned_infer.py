#!/usr/bin/env python3
"""
Quick inference script for the finetuned IndicF5 checkpoint.

Defaults:
  - Checkpoint: IndicExpansion/IndicF5/base_run_continue/model_68000.pt
  - Vocab:      IndicExpansion/IndicF5/indicf5_checkpoint/checkpoints/vocab.txt
Usage example:
  python run_finetuned_infer.py \
    --ref_audio path/to/ref.wav \
    --ref_text "Transcript of the reference audio." \
    --gen_text "Text you want the model to speak." \
    --output samples/out.wav
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# Make sure the local package is importable when run from repo root
REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.append(str(REPO_DIR))

from f5_tts.model import CFM, DiT  # noqa: E402
from f5_tts.model.utils import get_tokenizer  # noqa: E402
from f5_tts.infer.utils_infer import (  # noqa: E402
    infer_process,
    load_checkpoint,
    load_vocoder,
    preprocess_ref_audio_text,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with the finetuned IndicF5 checkpoint.")
    parser.add_argument("--ref_audio", required=True, help="Reference audio (<15s).")
    parser.add_argument(
        "--ref_text",
        default="",
        help="Transcript of reference audio. Leave empty to auto-transcribe (loads Whisper).",
    )
    parser.add_argument("--gen_text", required=True, help="Text to synthesize.")
    parser.add_argument("--output", default="samples/out.wav", help="Output wav path.")
    parser.add_argument(
        "--ckpt_path",
        default=str(REPO_DIR / "base_run_continue/model_68000.pt"),
        help="Path to finetuned checkpoint (.pt).",
    )
    parser.add_argument(
        "--vocab_path",
        default=str(REPO_DIR / "indicf5_checkpoint/checkpoints/vocab.txt"),
        help="Path to vocab.txt used in finetuning.",
    )
    parser.add_argument(
        "--use_local_vocos",
        action="store_true",
        help="Load vocos from local directory instead of HF cache.",
    )
    parser.add_argument(
        "--vocos_dir",
        default="checkpoints/vocos-mel-24khz",
        help="Folder containing vocos config.yaml and pytorch_model.bin when --use_local_vocos is set.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Generation speed factor (default 1.0).")
    return parser.parse_args()


def build_model(vocab_path: str, device: str):
    vocab_char_map, vocab_size = get_tokenizer(vocab_path, "custom")

    mel_spec_kwargs = dict(
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mel_channels=100,
        target_sample_rate=24000,
        mel_spec_type="vocos",
    )

    model = CFM(
        transformer=DiT(
            dim=1024,
            depth=22,
            heads=16,
            ff_mult=2,
            text_dim=512,
            conv_layers=4,
            text_num_embeds=vocab_size,
            mel_dim=mel_spec_kwargs["n_mel_channels"],
        ),
        mel_spec_kwargs=mel_spec_kwargs,
        vocab_char_map=vocab_char_map,
    ).to(device)

    return model, mel_spec_kwargs


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _ = build_model(args.vocab_path, device)
    model = load_checkpoint(model, ckpt_path=args.ckpt_path, device=device, dtype=torch.float32, use_ema=True)

    vocoder = load_vocoder(
        vocoder_name="vocos",
        is_local=args.use_local_vocos,
        local_path=args.vocos_dir,
        device=device,
    )

    ref_audio, ref_text = preprocess_ref_audio_text(args.ref_audio, args.ref_text, device=device)

    audio, sr, _ = infer_process(
        ref_audio,
        ref_text,
        args.gen_text,
        model,
        vocoder,
        mel_spec_type="vocos",
        speed=args.speed,
        device=device,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, np.array(audio, dtype=np.float32), sr)
    print(f"Saved synthesized audio to {output_path}")


if __name__ == "__main__":
    main()
