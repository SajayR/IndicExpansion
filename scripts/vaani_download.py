#!/usr/bin/env python

import os

from datasets import get_dataset_split_names, load_dataset

# HF dataset id
DATASET_ID = "ARTPARK-IISc/Vaani-transcription-part"

# Languages relevant to the hackathon that exist in IndicVoices-R
LANG_SUBSETS = ["Magadhi", "Bhojpuri", "Chhattisgarhi", "English"]


OUTPUT_ROOT = "/data/Vaani"  # change if you like
os.makedirs(OUTPUT_ROOT, exist_ok=True)

for lang in LANG_SUBSETS:
    print(f"\n=== {lang.upper()} ===")
    # Ask HF what splits exist for this subset (e.g. train / validation / test)
    try:
        splits = get_dataset_split_names(DATASET_ID, lang)
    except Exception as e:
        print(f"  [WARN] Could not get split names for {lang}: {e}")
        continue

    for split in splits:
        print(f"  -> downloading split: {split}")
        ds = load_dataset(DATASET_ID, lang, split=split, num_proc=3)

        save_dir = os.path.join(OUTPUT_ROOT, f"{lang}_{split}")
        ds.save_to_disk(save_dir)
        print(f"     saved to {save_dir}")
