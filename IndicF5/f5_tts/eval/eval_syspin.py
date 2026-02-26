import argparse
import contextlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
import torchaudio
from datasets import Dataset as HFDataset
from importlib.resources import files
from jiwer import cer, wer
from tqdm import tqdm
from transformers import AutoModel

from f5_tts.infer.utils_infer import load_checkpoint, load_vocoder
from f5_tts.model import CFM, DiT
from f5_tts.model.utils import get_tokenizer

# Audio / model defaults
target_sample_rate = 24000
n_mel_channels = 100
hop_length = 256
win_length = 1024
n_fft = 1024
mel_spec_type = "vocos"
target_rms = 0.1
nfe_step_default = 32
cfg_default = 2.0
sway_default = -1.0
speed_default = 1.0

SUPPORTED_LANG_CODES = {
    "as",
    "bn",
    "brx",
    "doi",
    "gu",
    "hi",
    "kn",
    "kok",
    "ks",
    "mai",
    "ml",
    "mni",
    "mr",
    "ne",
    "or",
    "pa",
    "sa",
    "sat",
    "sd",
    "ta",
    "te",
    "ur",
}

# common corpus / 3-letter tags to conformer language codes
LANG_ALIAS = {
    "guj": "gu",
    "hin": "hi",
    "eng": "hi",
    "en": "hi",
    "bho": "hi",
    "asm": "as",
    "ben": "bn",
    "mar": "mr",
    "mal": "ml",
    "kan": "kn",
    "tam": "ta",
    "tel": "te",
    "urd": "ur",
    "ori": "or",
    "pun": "pa",
    "san": "sa",
    "nep": "ne",
    "bod": "brx",
    "kas": "ks",
    "kon": "kok",
    "mai": "mai",
    "mni": "mni",
    "sat": "sat",
}

default_data_root = Path('/speedy/syspin/IndicF5/data')
default_dataset = default_data_root / "SYSPIN_SPICOR_char" / "test"
default_vocab = default_data_root / "SYSPIN_SPICOR_char" / "vocab.txt"
default_vocoder_path = "../checkpoints/charactr/vocos-mel-24khz"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SYSPIN finetuned checkpoints.")
    parser.add_argument("--ckpt-path", type=str, required=True, help="Path to checkpoint (.pt or .safetensors)")
    parser.add_argument("--data-dir", type=Path, default=default_dataset, help="Path to SYSPIN test split directory")
    parser.add_argument("--vocab-path", type=Path, default=default_vocab, help="Tokenizer vocab (custom char vocab)")
    parser.add_argument("--output-dir", type=Path, default=Path("syspin_eval"), help="Directory to save generations")
    parser.add_argument("--max-samples", type=int, default=10, help="Limit number of generations for quick smoke runs")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for deterministic pairing")
    parser.add_argument("--decoder", type=str, default="ctc", choices=["ctc", "rnnt"], help="ASR decoder to use")
    parser.add_argument("--nfe-step", type=int, default=nfe_step_default, help="ODE steps for sampling")
    parser.add_argument("--cfg-strength", type=float, default=cfg_default, help="Classifier-free guidance strength")
    parser.add_argument("--sway-coef", type=float, default=sway_default, help="Sway sampling coefficient")
    parser.add_argument("--speed", type=float, default=speed_default, help="Generation speed factor")
    parser.add_argument("--skip-asr", action="store_true", help="Only generate audio, skip ASR/WER calculation")
    parser.add_argument(
        "--fallback-language",
        type=str,
        default="hi",
        help="Fallback language code when parsing from filename fails (defaults to hi).",
    )
    parser.add_argument(
        "--vocoder-name", type=str, default=mel_spec_type, choices=["vocos", "bigvgan"], help="Vocoder backend"
    )
    return parser.parse_args()


def load_syspin_split(data_dir: Path) -> HFDataset:
    arrow_path = data_dir / "raw.arrow"
    if not arrow_path.exists():
        raise FileNotFoundError(f"raw.arrow not found in {data_dir}")
    return HFDataset.from_file(str(arrow_path))


def build_eval_pairs(dataset: HFDataset, seed: int, max_samples: int | None):
    rng = random.Random(seed)
    by_spk = defaultdict(list)
    for row in dataset:
        spk = row.get("speaker_id", "unknown")
        by_spk[spk].append(row)

    pairs = []
    for spk, rows in by_spk.items():
        rng.shuffle(rows)
        if len(rows) < 2:
            continue
        ref = rows[0]
        for target in rows[1:]:
            pairs.append((ref, target))

    rng.shuffle(pairs)
    if max_samples:
        pairs = pairs[:max_samples]
    return pairs


def prepare_audio(audio_path: str, desired_sr: int):
    audio, sr = torchaudio.load(audio_path)
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    if sr != desired_sr:
        resampler = torchaudio.transforms.Resample(sr, desired_sr)
        audio = resampler(audio)
    return audio, desired_sr


def transcribe(asr_model, wav_path: Path, language: str, decoder: str, device: str):
    wav, sr = torchaudio.load(str(wav_path))
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        wav = resampler(wav)
    wav = wav.to(device)
    return asr_model(wav, language, decoder)


def detect_language_from_filename(audio_path: str, fallback: str = "hi") -> tuple[str, bool]:
    stem = Path(audio_path).stem
    # Prefer explicit project naming: IISc_<...>Project_<lang>_*
    match = re.search(r"(?:IISc_[A-Za-z]+Project_)([A-Za-z]+)", stem, re.IGNORECASE)
    if match:
        raw = match.group(1).lower()
        if raw in LANG_ALIAS:
            candidate = LANG_ALIAS[raw]
        else:
            candidate = raw
        return candidate, candidate in SUPPORTED_LANG_CODES

    skip_tokens = {"iisc", "syspinproject", "spicorproject", "project"}
    tokens = re.split(r"[_.-]+", stem)
    unsupported_candidate = None
    for tok in tokens:
        t = tok.lower()
        if t in skip_tokens:
            continue
        if t in LANG_ALIAS:
            candidate = LANG_ALIAS[t]
            if candidate in SUPPORTED_LANG_CODES:
                return candidate, True
        if t in SUPPORTED_LANG_CODES:
            return t, True
        if t.isalpha() and unsupported_candidate is None:
            unsupported_candidate = t
    # No language token found; assume fallback (treated as supported).
    if unsupported_candidate is not None:
        return unsupported_candidate, False
    return fallback, True


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_ctx = torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_syspin_split(args.data_dir)
    pairs = build_eval_pairs(dataset, args.seed, args.max_samples)
    if not pairs:
        raise RuntimeError("No eval pairs could be built. Make sure the dataset has at least two samples per speaker.")

    vocab_char_map, vocab_size = get_tokenizer(str(args.vocab_path), "custom")

    model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
    model = CFM(
        transformer=DiT(**model_cfg, text_num_embeds=vocab_size, mel_dim=n_mel_channels),
        mel_spec_kwargs=dict(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mel_channels=n_mel_channels,
            target_sample_rate=target_sample_rate,
            mel_spec_type=mel_spec_type,
        ),
        vocab_char_map=vocab_char_map,
    )
    model = load_checkpoint(
        model,
        ckpt_path=args.ckpt_path,
        device=device,
        dtype=torch.float32 if args.vocoder_name == "bigvgan" else None,
        use_ema=True,
    )
    model.eval()

    vocoder = load_vocoder(vocoder_name=args.vocoder_name, is_local=False, local_path=default_vocoder_path, device=device)
    vocoder.eval()

    asr_model = None
    if not args.skip_asr:
        asr_model = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)
        asr_model = asr_model.to(device)
        asr_model.eval()

    results = []
    for idx, (ref_row, target_row) in enumerate(tqdm(pairs, desc="Running inference")):
        ref_audio, _ = prepare_audio(ref_row["audio_path"], target_sample_rate)
        rms = torch.sqrt(torch.mean(torch.square(ref_audio)))
        if rms < target_rms:
            ref_audio = ref_audio * target_rms / rms

        ref_text = ref_row["text"]
        gen_text = target_row["text"]
        if len(ref_text.encode("utf-8")) == 0:
            ref_text = " "
        ref_audio_len = ref_audio.shape[-1] // hop_length
        ref_text_len = max(len(ref_text.encode("utf-8")), 1)
        gen_text_len = len(gen_text.encode("utf-8"))
        duration = ref_audio_len + int(ref_audio_len / ref_text_len * gen_text_len / args.speed)

        with torch.inference_mode(), autocast_ctx:
            generated, _ = model.sample(
                cond=ref_audio.to(device),
                text=[ref_text + " " + gen_text],
                duration=duration,
                lens=torch.tensor([ref_audio_len], device=device),
                steps=args.nfe_step,
                cfg_strength=args.cfg_strength,
                sway_sampling_coef=args.sway_coef,
            )
            generated = generated[:, ref_audio_len:, :]
            gen_mel_spec = generated.permute(0, 2, 1)
            if args.vocoder_name == "vocos":
                gen_wave = vocoder.decode(gen_mel_spec)
            else:
                gen_wave = vocoder(gen_mel_spec).squeeze(0)

        if gen_wave.dim() == 1:
            gen_wave = gen_wave.unsqueeze(0)
        gen_wave = gen_wave.cpu().to(torch.float32)

        gen_wave_path = args.output_dir / f"{idx:04d}_{target_row.get('speaker_id', 'spk')}.wav"
        torchaudio.save(str(gen_wave_path), gen_wave, target_sample_rate)

        sample_result = {
            "idx": idx,
            "speaker_id": target_row.get("speaker_id", "unknown"),
            "ref_audio": ref_row["audio_path"],
            "ref_text": ref_text,
            "target_text": gen_text,
            "gen_audio": str(gen_wave_path),
        }

        if asr_model is not None:
            lang_code, lang_supported = detect_language_from_filename(target_row["audio_path"], args.fallback_language)
            asr_lang = lang_code if lang_supported else args.fallback_language
            with torch.inference_mode(), autocast_ctx:
                transcription = transcribe(asr_model, gen_wave_path, asr_lang, args.decoder, device)
            sample_result["asr_text"] = transcription
            sample_result["wer"] = wer(gen_text, transcription)
            sample_result["cer"] = cer(gen_text, transcription)
            sample_result["language"] = lang_code
            sample_result["fallback_language_used"] = not lang_supported

        results.append(sample_result)

    with open(args.output_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if not args.skip_asr:
        wers = [r["wer"] for r in results]
        mean_wer = sum(wers) / len(wers)
        non_fallback_wers = [r["wer"] for r in results if not r.get("fallback_language_used", False)]
        cers = [r["cer"] for r in results]
        mean_cer = sum(cers) / len(cers)
        non_fallback_cers = [r["cer"] for r in results if not r.get("fallback_language_used", False)]
        if non_fallback_wers:
            mean_non_fallback_wer = sum(non_fallback_wers) / len(non_fallback_wers)
            mean_non_fallback_cer = sum(non_fallback_cers) / len(non_fallback_cers) if non_fallback_cers else 0.0
            print(
                f"\nFinished. Mean WER over {len(wers)} samples: {mean_wer * 100:.2f}%"
                f" | Mean CER: {mean_cer * 100:.2f}%"
                f" | Non-fallback WER over {len(non_fallback_wers)} samples: {mean_non_fallback_wer * 100:.2f}%"
                f" | Non-fallback CER over {len(non_fallback_cers)} samples: {mean_non_fallback_cer * 100:.2f}%"
            )
        else:
            print(
                f"\nFinished. Mean WER over {len(wers)} samples: {mean_wer * 100:.2f}%"
                f" | Mean CER: {mean_cer * 100:.2f}% (no non-fallback samples)"
            )
    else:
        print(f"\nFinished. Generated {len(results)} samples to {args.output_dir}")


if __name__ == "__main__":
    main()
