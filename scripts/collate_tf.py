#!/usr/bin/env python

import json
from pathlib import Path

from datasets import Dataset
from datasets.arrow_writer import ArrowWriter
from tqdm import tqdm


# ---- PATHS ----

# Existing SYSPIN dataset (produced by your script)
SYSPIN_ROOT = Path("/data/syspin_dataset/data/data/SYSPIN_SPICOR_char")

# Extracted wavs + manifests for IndicVoices
INDIC_ROOT = Path("/data/indicvoices_wav")

# Extracted wavs + manifests for Vaani (Bhojpuri / Chhattisgarhi / Magadhi)
VAANI_ROOT = Path("/data/vaani_wav")

# Output combined dataset
OUT_ROOT = Path("/data/syspin_dataset/data/SYSPIN_SPICOR_plus_IV_VAANI_char")


# IndicVoices languages and splits we want to add (all go to TRAIN)
INDIC_LANGS = ["Hindi", "Bengali", "Marathi", "Telugu", "Kannada", "Maithili", "Gujarati"]
INDIC_SPLITS = ["train", "test"]  # if you also have 'validation', you can add it here

# Vaani languages and splits (all go to TRAIN)
VAANI_LANGS = ["Bhojpuri", "Chhattisgarhi", "Magadhi"]
VAANI_SPLITS = ["train", "test", "validation"]


def iter_manifest_rows(root: Path, langs, splits, prefix: str):
    """
    Iterate over all manifest.jsonl rows under:
      root/<Lang>/<split>/manifest.jsonl

    Yields dicts with schema compatible with SYSPIN:
      {audio_path, text, raw_text, duration, speaker_id}
    """
    for lang in langs:
        for split in splits:
            manifest_path = root / lang / split / "manifest.jsonl"
            if not manifest_path.exists():
                continue

            print(f"  [+] reading {manifest_path}")
            with open(manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)

                    audio_path = row.get("audio_path")
                    if not audio_path:
                        continue

                    text = (row.get("text") or "").strip()
                    raw_text = (row.get("raw_text") or text).strip()
                    if not text:
                        # skip examples without usable text
                        continue

                    duration = float(row.get("duration", 0.0))
                    if duration <= 0:
                        continue

                    spk = str(row.get("speaker_id", "spk"))
                    speaker_id = f"{prefix}_{lang}_{spk}"

                    yield {
                        "audio_path": audio_path,
                        "text": text,
                        "raw_text": raw_text,
                        "duration": duration,
                        "speaker_id": speaker_id,
                    }


def copy_arrow_to_writer(arrow_path: Path, writer, durations, vocab, desc: str):
    """
    Copy an existing arrow dataset into an ArrowWriter,
    updating durations + vocab on the fly.
    """
    ds = Dataset.from_file(str(arrow_path))
    for ex in tqdm(ds, desc=desc, total=len(ds)):
        writer.write(ex)
        durations.append(float(ex["duration"]))
        vocab.update(list(ex["text"]))


def write_split_from_ds(src_arrow: Path, out_dir: Path, split_name: str):
    """
    Copy a single split (e.g. original test) as-is to new OUT_ROOT/split_name.
    Returns (num_examples, durations, vocab_set)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    arrow_out = out_dir / "raw.arrow"
    durations = []
    vocab = set()

    with ArrowWriter(path=str(arrow_out)) as writer:
        copy_arrow_to_writer(src_arrow, writer, durations, vocab, desc=f"copy {split_name}")
        num_examples, num_bytes = writer.finalize()
        print(f"[{split_name}] wrote {num_examples} examples, {num_bytes} bytes to {arrow_out}")

    # duration.json
    with open(out_dir / "duration.json", "w", encoding="utf-8") as f:
        json.dump({"duration": durations}, f, ensure_ascii=False)

    # vocab.txt
    with open(out_dir / "vocab.txt", "w", encoding="utf-8") as f:
        for ch in sorted(vocab):
            f.write(ch + "\n")

    return num_examples, durations, vocab


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # ---------------------- 1) New TEST split = copy original test ---------------------- #
    orig_test_arrow = SYSPIN_ROOT / "test" / "raw.arrow"
    if not orig_test_arrow.exists():
        raise FileNotFoundError(f"Original test arrow not found at {orig_test_arrow}")

    test_dir = OUT_ROOT / "test"
    test_count, test_durations, test_vocab = write_split_from_ds(orig_test_arrow, test_dir, "test")

    # ---------------------- 2) New TRAIN split = SYSPIN train + IndicVoices + Vaani ---- #
    orig_train_arrow = SYSPIN_ROOT / "train" / "raw.arrow"
    if not orig_train_arrow.exists():
        raise FileNotFoundError(f"Original train arrow not found at {orig_train_arrow}")

    train_dir = OUT_ROOT / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    train_arrow_out = train_dir / "raw.arrow"

    train_durations = []
    train_vocab = set()
    train_count = 0

    with ArrowWriter(path=str(train_arrow_out)) as writer:
        # 2a) copy original SYSPIN train
        copy_arrow_to_writer(orig_train_arrow, writer, train_durations, train_vocab, desc="SYSPIN train")
        train_count += len(train_durations)  # for now, this equals originals

        # 2b) add IndicVoices (all splits) to TRAIN
        print("\n[TRAIN] Adding IndicVoices...")
        for ex in tqdm(list(iter_manifest_rows(INDIC_ROOT, INDIC_LANGS, INDIC_SPLITS, prefix="IV")),
                       desc="IndicVoices examples"):
            writer.write(ex)
            train_durations.append(float(ex["duration"]))
            train_vocab.update(list(ex["text"]))
            train_count += 1

        # 2c) add Vaani to TRAIN
        print("\n[TRAIN] Adding Vaani...")
        for ex in tqdm(list(iter_manifest_rows(VAANI_ROOT, VAANI_LANGS, VAANI_SPLITS, prefix="VAANI")),
                       desc="Vaani examples"):
            writer.write(ex)
            train_durations.append(float(ex["duration"]))
            train_vocab.update(list(ex["text"]))
            train_count += 1

        num_written, num_bytes = writer.finalize()
        print(f"[train] wrote {num_written} examples, {num_bytes} bytes to {train_arrow_out}")

    # duration.json for TRAIN
    with open(train_dir / "duration.json", "w", encoding="utf-8") as f:
        json.dump({"duration": train_durations}, f, ensure_ascii=False)

    # vocab.txt for TRAIN
    with open(train_dir / "vocab.txt", "w", encoding="utf-8") as f:
        for ch in sorted(train_vocab):
            f.write(ch + "\n")

    # ---------------------- 3) Top-level RAW = SYSPIN raw + all external --------------- #
    raw_arrow_in = SYSPIN_ROOT / "raw.arrow"
    if not raw_arrow_in.exists():
        raise FileNotFoundError(f"Original raw.arrow not found at {raw_arrow_in}")

    raw_arrow_out = OUT_ROOT / "raw.arrow"
    all_durations = []
    all_vocab = set()
    total_count = 0

    with ArrowWriter(path=str(raw_arrow_out)) as writer:
        # copy original SYSPIN raw
        copy_arrow_to_writer(raw_arrow_in, writer, all_durations, all_vocab, desc="SYSPIN raw")
        total_count += len(all_durations)

        # add IndicVoices again
        print("\n[RAW] Adding IndicVoices...")
        for ex in tqdm(list(iter_manifest_rows(INDIC_ROOT, INDIC_LANGS, INDIC_SPLITS, prefix="IV")),
                       desc="IndicVoices examples (raw)"):
            writer.write(ex)
            all_durations.append(float(ex["duration"]))
            all_vocab.update(list(ex["text"]))
            total_count += 1

        # add Vaani again
        print("\n[RAW] Adding Vaani...")
        for ex in tqdm(list(iter_manifest_rows(VAANI_ROOT, VAANI_LANGS, VAANI_SPLITS, prefix="VAANI")),
                       desc="Vaani examples (raw)"):
            writer.write(ex)
            all_durations.append(float(ex["duration"]))
            all_vocab.update(list(ex["text"]))
            total_count += 1

        num_written, num_bytes = writer.finalize()
        print(f"[raw] wrote {num_written} examples, {num_bytes} bytes to {raw_arrow_out}")

    # duration.json + vocab.txt at top-level (for F5 loader)
    with open(OUT_ROOT / "duration.json", "w", encoding="utf-8") as f:
        json.dump({"duration": all_durations}, f, ensure_ascii=False)

    with open(OUT_ROOT / "vocab.txt", "w", encoding="utf-8") as f:
        for ch in sorted(all_vocab):
            f.write(ch + "\n")

    # metadata.json
    total_hours = sum(all_durations) / 3600.0 if all_durations else 0.0
    summary = {
        "dataset": "SYSPIN_SPICOR_plus_IV_VAANI_char",
        "total_samples": total_count,
        "total_hours": round(total_hours, 3),
        "vocab_size": len(all_vocab),
        "splits": {"train": train_count, "test": test_count},
        "sources": {
            "syspin_root": str(SYSPIN_ROOT),
            "indicvoices_root": str(INDIC_ROOT),
            "vaani_root": str(VAANI_ROOT),
        },
    }
    with open(OUT_ROOT / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nSummary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
