#!/usr/bin/env python

import json
import os
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_from_disk
from tqdm import tqdm

# Where your saved-to-disk subsets live (from your previous script)
SAVED_ROOT = Path("/data/IndicVoicesR")

# Where to dump decoded wavs + manifests
OUT_ROOT = Path("/data/indicvoices_wav")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

LANG_SUBSETS = [
    "Hindi",
    "Bengali",
    "Marathi",
    "Telugu",
    "Kannada",
    "Maithili",
    "Gujarati",
]


def find_splits_for_lang(lang: str):
    """
    Look for directories like '<lang>_train', '<lang>_test', etc. under SAVED_ROOT
    and return the split names ['train', 'test', ...].
    """
    splits = []
    prefix = f"{lang}_"
    for name in os.listdir(SAVED_ROOT):
        full = SAVED_ROOT / name
        if not full.is_dir():
            continue
        if not name.startswith(prefix):
            continue
        split = name[len(prefix) :]
        splits.append(split)
    return sorted(splits)


def main():
    for lang in LANG_SUBSETS:
        splits = find_splits_for_lang(lang)
        if not splits:
            print(f"[WARN] No saved splits found for {lang} under {SAVED_ROOT}")
            continue

        for split in splits:
            ds_dir = SAVED_ROOT / f"{lang}_{split}"
            print(f"\n=== {lang} / {split} ===")
            print(f"  loading from {ds_dir}")

            ds = load_from_disk(str(ds_dir))

            # Decode audio so ex['audio'] -> {'array', 'sampling_rate', 'path', ...}
            ds = ds.cast_column("audio", Audio(decode=True))

            out_dir = OUT_ROOT / lang / split
            out_dir.mkdir(parents=True, exist_ok=True)

            manifest_path = out_dir / "manifest.jsonl"
            mf = open(manifest_path, "w", encoding="utf-8")

            for idx, ex in enumerate(tqdm(ds, desc=f"{lang}-{split}", total=len(ds))):
                audio = ex["audio"]
                arr = audio["array"]
                sr = audio["sampling_rate"]

                speaker_id = str(ex.get("speaker_id", "spk"))
                utt_id = f"{lang}_{speaker_id}_{split}_{idx:07d}"

                wav_path = out_dir / f"{utt_id}.wav"
                sf.write(str(wav_path), arr, sr)

                # duration: use HF duration if present, else compute
                if "duration" in ex and ex["duration"] is not None:
                    duration = float(ex["duration"])
                else:
                    duration = float(len(arr) / sr)

                # prefer normalized text if present, else fall back
                text = (
                    ex.get(
                        "normalized"
                    )  # or ex.get("text") or ex.get("verbatim") or ""
                )
                raw_text = ex.get("text")  # or ex.get("verbatim") or text

                row = {
                    "audio_path": str(wav_path),
                    "text": text.strip(),
                    "raw_text": raw_text.strip(),
                    "duration": duration,
                    "speaker_id": speaker_id,
                    "lang": ex.get("lang", lang),
                }
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")

            mf.close()
            print(f"  -> wrote {manifest_path}")

    print("\nDone extracting from /data/IndicVoicesR to /data/indicvoices_wav")


if __name__ == "__main__":
    main()
