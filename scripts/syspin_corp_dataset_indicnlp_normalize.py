import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from datasets.arrow_writer import ArrowWriter
from importlib.resources import files
from tqdm import tqdm

from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
#from indic_numtowords import num2words
import re


# ---- CONFIG ----

CORPUS_ROOT = "/data/syspin_corp/IISc_SYSPIN_Data"
DATASET_NAME = "SYSPIN_SPICOR_char"

MIN_DURATION = 0.4
MAX_DURATION = 30.0
DEFAULT_TEST_RATIO = 0.001
DEFAULT_SEED = 1337


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare SYSPIN corpus for F5-TTS.")
    parser.add_argument("--corpus-root", type=str, default=CORPUS_ROOT, help="Root path to IISc_SYSPIN_Data")
    parser.add_argument("--dataset-name", type=str, default=DATASET_NAME, help="Output dataset folder name")
    parser.add_argument("--min-duration", type=float, default=MIN_DURATION, help="Minimum clip length in seconds")
    parser.add_argument("--max-duration", type=float, default=MAX_DURATION, help="Maximum clip length in seconds")
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help="Fraction of clips to reserve for test split per speaker",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed used for deterministic splits")
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="Skip train/test split and only emit a single dataset directory (legacy behaviour).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default='/data/syspin_dataset/data',
        help="Override output root (defaults to <repo>/data/{dataset-name}).",
    )
    return parser.parse_args()


# ---------------------- language / normalization helpers ---------------------- #

# Map pieces of speaker folder name → (normalizer_lang, num2words_lang)
# normalizer_lang is SCRIPT-based (what IndicNLP expects)
# num_lang is LANGUAGE-based (what indic-numtowords expects)
LANG_MAP = {
    "Hindi": ("hi", "hi"),
    "Bengali": ("bn", "bn"),
    "Marathi": ("hi", "mr"),
    "Telugu": ("te", "te"),
    "Gujarati": ("gu", "gu"),
    "Kannada": ("kn", "kn"),
    "Maithili": ("hi", "mai"),
    # For these, we just reuse Hindi numbers & Devanagari normalizer
    "Bhojpuri": ("hi", "hi"),
    "Magadhi": ("hi", "hi"),
    "Chhattisgarhi": ("hi", "hi"),
    # English: no Indic normalizer, but we still use num2words("en")
    "English": (None, "en"),
}


def infer_lang_codes_from_speaker_dir(spk_name: str):
    """
    Infer (normalizer_lang, num_lang) from the speaker directory name.
    Fallback: (None, None) if nothing matches.
    """
    for key, (norm_lang, num_lang) in LANG_MAP.items():
        if key.lower() in spk_name.lower():
            return norm_lang, num_lang
    return None, None


_normalizer_factory = IndicNormalizerFactory()
_normalizer_cache = {}


def get_normalizer(norm_lang: str, remove_nuktas: bool = False):
    """
    Cached construction of IndicNLP normalizers.
    norm_lang is a script/lang code as expected by IndicNormalizerFactory (hi, bn, gu, kn, te, ...).
    """
    if norm_lang is None:
        return None
    key = (norm_lang, remove_nuktas)
    if key not in _normalizer_cache:
        _normalizer_cache[key] = _normalizer_factory.get_normalizer(norm_lang, remove_nuktas=remove_nuktas)
    return _normalizer_cache[key]

BRACED_NUM_PAIR_RE = re.compile(r"\{([^{}]*)\}\s*\{([^{}]*)\}")

def strip_number_brace_pairs(text: str) -> str:
    """
    Convert patterns like:
        "... {1984}{ એક હજાર નવ સો ચોરાસી } ..."
    into:
        "... એક હજાર નવ સો ચોરાસી ..."
    i.e., drop the first (numeric) brace block, keep the second (words) without braces.
    """

    def _repl(m: re.Match) -> str:
        # m.group(1) is the numeric bit, m.group(2) is the words
        words = m.group(2).strip()
        if not words:
            return ""
        # Surround with spaces; later whitespace collapse will clean this up
        return " " + words + " "

    return BRACED_NUM_PAIR_RE.sub(_repl, text)


def normalize_text_for_speaker(text: str, spk_name: str) -> str:
    """
    Text normalization for one utterance given its speaker dir name:
    - strip {digits}{words} pairs -> keep words
    - infer language from speaker name
    - apply IndicNLP normalizer if applicable
    """

    # 1) Strip brace-style number annotations
    out = strip_number_brace_pairs(text)

    # 2) Script-level normalization (Indic only)
    norm_lang, _ = infer_lang_codes_from_speaker_dir(spk_name)
    normalizer = get_normalizer(norm_lang, remove_nuktas=False) if norm_lang else None
    if normalizer is not None:
        out = normalizer.normalize(out)

    # 3) Whitespace cleanup
    out = " ".join(out.split())
    return out

# ---------------------------------------------------------------------------- #

def collect_samples(corpus_root: Path, min_duration: float, max_duration: float):
    result = []
    duration_list = []
    text_vocab_set = set()

    speaker_dirs = sorted([p for p in corpus_root.iterdir() if p.is_dir()])
    print(f"Found {len(speaker_dirs)} speaker dirs under {corpus_root}")

    total_transcripts = 0
    total_matched = 0
    total_missing_audio = 0
    total_bad_duration = 0

    for spk_dir in tqdm(speaker_dirs, desc="Speakers"):
        json_files = list(spk_dir.glob("*Transcripts.json"))
        if not json_files:
            continue

        transcripts_path = json_files[0]

        try:
            with open(transcripts_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load JSON {transcripts_path}: {e}")
            continue

        transcripts = meta.get("Transcripts", {})
        if not isinstance(transcripts, dict) or not transcripts:
            continue

        # NOTE: corpus layout uses 'wavs' dir
        wavs_dir = spk_dir / "wav"
        if not wavs_dir.exists():
            print(f"[WARN] No 'wavs' dir in {spk_dir}, skipping")
            continue

        wav_by_stem = {}
        wav_by_name = {}
        for wav_path in wavs_dir.rglob("*.wav"):
            wav_by_stem[wav_path.stem] = wav_path
            wav_by_name[wav_path.name] = wav_path

        spk_transcripts = len(transcripts)
        spk_matched = 0
        spk_missing = 0
        spk_bad_dur = 0

        for utt_id, utt_info in transcripts.items():
            if not isinstance(utt_info, dict):
                continue

            transcript_text = utt_info.get("Transcript", "")
            if not transcript_text:
                continue
            transcript_text = transcript_text.strip()
            if not transcript_text:
                continue

            # Find corresponding wav
            wav_path = None
            if utt_id in wav_by_stem:
                wav_path = wav_by_stem[utt_id]
            else:
                if utt_id in wav_by_name:
                    wav_path = wav_by_name[utt_id]
                else:
                    candidate = utt_id + ".wav"
                    if candidate in wav_by_name:
                        wav_path = wav_by_name[candidate]

            if wav_path is None:
                spk_missing += 1
                continue

            try:
                info = sf.info(str(wav_path))
                duration = float(info.duration)
            except Exception as e:
                print(f"[WARN] Failed to read {wav_path}: {e}")
                spk_missing += 1
                continue

            if duration < min_duration or duration > max_duration:
                spk_bad_dur += 1
                continue

            # --- text normalization + number expansion here ---
            norm_text = normalize_text_for_speaker(transcript_text, spk_dir.name)

            result.append(
                {
                    "audio_path": str(wav_path),
                    "text": norm_text,
                    "raw_text": transcript_text,
                    "duration": duration,
                    "speaker_id": spk_dir.name,
                }
            )
            duration_list.append(duration)
            text_vocab_set.update(list(norm_text))
            spk_matched += 1

        total_transcripts += spk_transcripts
        total_matched += spk_matched
        total_missing_audio += spk_missing
        total_bad_duration += spk_bad_dur

        if spk_transcripts > 0:
            print(
                f"[SPK] {spk_dir.name}: transcripts={spk_transcripts}, "
                f"matched={spk_matched}, missing_audio={spk_missing}, bad_duration={spk_bad_dur}"
            )

    print(f"\nGlobal stats:")
    print(f"  total transcripts:     {total_transcripts}")
    print(f"  total matched samples: {total_matched}")
    print(f"  total missing audio:   {total_missing_audio}")
    print(f"  total bad duration:    {total_bad_duration}")
    return result, duration_list, text_vocab_set


from datasets.arrow_writer import ArrowWriter

def write_split(split_dir: Path, samples, vocab_set):
    split_dir.mkdir(parents=True, exist_ok=True)
    raw_arrow_path = split_dir / "raw.arrow"

    with ArrowWriter(path=str(raw_arrow_path)) as writer:
        for ex in tqdm(samples, desc=f"Writing to {split_dir.name}/raw.arrow ..."):
            writer.write(ex)
        # IMPORTANT: actually flush + write schema/footer
        num_examples, num_bytes = writer.finalize()
        print(f"[{split_dir.name}] wrote {num_examples} examples, {num_bytes} bytes")

    duration_json_path = split_dir / "duration.json"
    with open(duration_json_path, "w", encoding="utf-8") as f:
        json.dump({"duration": [s["duration"] for s in samples]}, f, ensure_ascii=False)

    vocab_path = split_dir / "vocab.txt"
    with open(vocab_path, "w", encoding="utf-8") as f:
        for ch in sorted(vocab_set):
            f.write(ch + "\n")

    return raw_arrow_path, duration_json_path, vocab_path



def split_by_speaker(samples, test_ratio, seed):
    rng = random.Random(seed)
    train, test = [], []
    by_spk = defaultdict(list)
    for sample in samples:
        by_spk[sample.get("speaker_id", "unknown")].append(sample)

    for spk, items in by_spk.items():
        rng.shuffle(items)
        if len(items) == 1:
            train.extend(items)
            continue
        test_count = max(1, int(len(items) * test_ratio))
        test.extend(items[:test_count])
        train.extend(items[test_count:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def main():
    args = parse_args()

    corpus_root = Path(args.corpus_root)
    if not corpus_root.exists():
        raise FileNotFoundError(f"Corpus root not found: {corpus_root}")

    samples, duration_list, text_vocab_set = collect_samples(
        corpus_root=corpus_root, min_duration=args.min_duration, max_duration=args.max_duration
    )

    root_for_f5 = Path(args.output_root) if args.output_root else Path(str(files("f5_tts").joinpath("../../")))
    save_dir = root_for_f5 / "data" / args.dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving to {save_dir} ...")
    print(f"Total kept samples: {len(samples)}")

    if args.no_split:
        raw_arrow_path, duration_json_path, vocab_path = write_split(save_dir, samples, text_vocab_set)
        split_summary = {"train": len(samples), "test": 0}
    else:
        train_samples, test_samples = split_by_speaker(samples, args.test_ratio, args.seed)
        raw_arrow_path, duration_json_path, vocab_path = write_split(save_dir, samples, text_vocab_set)
        train_dir = save_dir / "train"
        test_dir = save_dir / "test"
        write_split(train_dir, train_samples, text_vocab_set)
        write_split(test_dir, test_samples, text_vocab_set)
        split_summary = {"train": len(train_samples), "test": len(test_samples)}

    total_hours = sum(duration_list) / 3600.0 if duration_list else 0.0
    summary = {
        "dataset": args.dataset_name,
        "total_samples": len(samples),
        "total_hours": round(total_hours, 3),
        "vocab_size": len(text_vocab_set),
        "splits": split_summary,
        "config": {
            "min_duration": args.min_duration,
            "max_duration": args.max_duration,
            "test_ratio": args.test_ratio if not args.no_split else 0.0,
            "seed": args.seed,
        },
    }
    with open(save_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nDataset: {args.dataset_name}")
    print(f"Sample count: {len(samples)}")
    print(f"Vocab size: {len(text_vocab_set)}")
    print(f"Total hours: {total_hours:.2f} h")
    print(
        f"Files written:\n  - {raw_arrow_path}\n  - {duration_json_path}\n  - {vocab_path}\n  - {save_dir / 'metadata.json'}"
    )
    if not args.no_split:
        print(f"Splits -> train: {split_summary['train']} | test: {split_summary['test']}")


if __name__ == "__main__":
    main()
