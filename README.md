# IndicF5-VC

**IndicF5-VC** is a multilingual, accent-aware Indic TTS + voice cloning pipeline inspired by F5-TTS/IndicF5.  
It supports **transcript-free voice cloning** by using a multilingual ASR model to auto-transcribe the reference audio.

## Features
- Multilingual Indic TTS (Indic scripts)
- Voice + accent cloning from a short reference clip (≈ 2–10s)
- **ASR-assisted** reference transcription (no manual transcript needed)
- Conditional Flow Matching acoustic model → mel spectrogram → neural vocoder (e.g., VOCOS)

## High-level Pipeline
Reference Audio → ASR → (auto transcript)  
Reference Audio → Reference Encoder (voice/accent)  
Target Text → Text Normalization/Tokenization  
All conditions → Conditional Flow Matching Acoustic Model → Mel → Vocoder → Waveform

## Dataset (IndicMix-1.8k)
Aggregated ~1,800 hours across 10 Indic languages/dialects (e.g., Hindi, Bengali, Marathi, Telugu, Bhojpuri, Kannada, Magadhi, Chhattisgarhi, Maithili, Gujarati) from mixed public corpora.

## Evaluation (Planned)
- Intelligibility: WER/CER via ASR on synthesized audio
- Human listening tests: MOS, accent similarity, speaker similarity
- Optional: speaker embedding cosine similarity (e.g., ECAPA-TDNN)
