"""
Streamlit UI for running a finetuned IndicF5 checkpoint (CPU-only).

Run:
  pip install streamlit
  streamlit run IndicF5/streamlit_finetuned_app.py
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import time
from pathlib import Path

# Force CPU-only (keep GPU free for other tasks).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import soundfile as sf
import torch

try:
    import streamlit as st
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "streamlit is required. Install with: pip install streamlit\n"
        f"Original import error: {exc}"
    ) from exc


APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from f5_tts.infer.utils_infer import infer_process, load_vocoder, preprocess_ref_audio_text  # noqa: E402
from f5_tts.model import CFM, DiT  # noqa: E402
from f5_tts.model.utils import get_tokenizer  # noqa: E402


DEVICE = "cpu"
DTYPE = torch.float32


def _default_path(*parts: str) -> str:
    return str((APP_DIR.joinpath(*parts)).resolve())


DEFAULT_CKPT_PATH = _default_path("base_run_continue", "model_68000.pt")
DEFAULT_VOCAB_PATH = _default_path("indicf5_checkpoint", "checkpoints", "vocab.txt")
DEFAULT_LOCAL_VOCOS_DIR = _default_path("checkpoints", "vocos-mel-24khz")


def build_model(vocab_path: str, device: str = DEVICE) -> CFM:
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

    return model


def load_checkpoint_cpu(model: torch.nn.Module, ckpt_path: str, use_ema: bool = True) -> torch.nn.Module:
    model = model.to(dtype=DTYPE)

    ckpt_path = str(ckpt_path)
    ckpt_type = ckpt_path.split(".")[-1].lower()
    if ckpt_type == "safetensors":
        from safetensors.torch import load_file

        checkpoint = load_file(ckpt_path, device="cpu")
        if use_ema:
            checkpoint = {"ema_model_state_dict": checkpoint}
        else:
            checkpoint = {"model_state_dict": checkpoint}
    else:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    if use_ema:
        if "ema_model_state_dict" not in checkpoint:
            raise KeyError("Checkpoint is missing 'ema_model_state_dict'. Try disabling EMA load.")
        model_state_dict = {
            k.replace("ema_model.", ""): v
            for k, v in checkpoint["ema_model_state_dict"].items()
            if k not in ["initted", "step"]
        }
        # backward-compat patch (305e3ea)
        for key in ["mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"]:
            model_state_dict.pop(key, None)
    else:
        if "model_state_dict" not in checkpoint:
            raise KeyError("Checkpoint is missing 'model_state_dict'. Try enabling EMA load.")
        model_state_dict = checkpoint["model_state_dict"]
        for key in ["mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"]:
            model_state_dict.pop(key, None)

    model.load_state_dict(model_state_dict, strict=True)
    del checkpoint, model_state_dict
    return model.to(DEVICE).eval()


@st.cache_resource(show_spinner=False)
def load_resources(
    ckpt_path: str,
    vocab_path: str,
    use_ema: bool,
    use_local_vocos: bool,
    vocos_dir: str,
) -> tuple[CFM, object]:
    model = build_model(vocab_path, device=DEVICE)
    model = load_checkpoint_cpu(model, ckpt_path=ckpt_path, use_ema=use_ema)

    vocoder = load_vocoder(
        vocoder_name="vocos",
        is_local=use_local_vocos,
        local_path=vocos_dir,
        device=DEVICE,
    )
    return model, vocoder


def wav_bytes_from_np(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio.astype(np.float32), sample_rate, format="WAV")
    return buf.getvalue()


def main() -> None:
    st.set_page_config(page_title="IndicF5 finetuned inference (CPU)", layout="wide")

    st.title("IndicF5 finetuned inference (CPU-only)")
    st.caption("Loads tokenizer vocab + vocoder separately; runs inference on CPU to keep GPU free.")

    with st.sidebar:
        st.header("Model")
        ckpt_path = st.text_input("Checkpoint (.pt/.safetensors)", value=DEFAULT_CKPT_PATH)
        vocab_path = st.text_input("Tokenizer vocab.txt", value=DEFAULT_VOCAB_PATH)
        use_ema = st.checkbox("Load EMA weights", value=True)

        st.header("Vocoder")
        use_local_vocos = st.checkbox("Use local vocos dir", value=False)
        vocos_dir = st.text_input("Local vocos dir", value=DEFAULT_LOCAL_VOCOS_DIR, disabled=not use_local_vocos)

        st.header("Inference")
        speed = st.slider("Speed", min_value=0.3, max_value=3.0, value=1.0, step=0.1)
        nfe_step = st.slider("Steps (nfe_step)", min_value=8, max_value=64, value=32, step=1)
        cfg_strength = st.slider("CFG strength", min_value=0.0, max_value=4.0, value=2.0, step=0.1)
        sway_sampling_coef = st.slider("Sway sampling coef", min_value=-3.0, max_value=3.0, value=-1.0, step=0.1)
        cross_fade_duration = st.slider("Cross-fade (sec)", min_value=0.0, max_value=0.5, value=0.15, step=0.01)
        clip_short = st.checkbox("Clip reference audio to ~15s", value=True)

    col_left, col_right = st.columns([1, 1], gap="large")
    with col_left:
        st.subheader("Inputs")
        ref_audio_upload = st.file_uploader("Reference audio (wav preferred)", type=["wav", "mp3", "m4a", "flac"])
        ref_text = st.text_area(
            "Reference transcript (required)",
            help="Keep this close to the reference audio. Auto-transcribe is disabled here to avoid heavy downloads.",
            height=80,
        )
        gen_text = st.text_area("Text to synthesize", height=160)
        synthesize = st.button("Synthesize", type="primary", disabled=ref_audio_upload is None)

    with col_right:
        st.subheader("Output")
        output_placeholder = st.empty()

    if not synthesize:
        return

    if ref_audio_upload is None:
        st.error("Please upload a reference audio file.")
        return
    if not ref_text.strip():
        st.error("Reference transcript is required (auto-transcribe disabled).")
        return
    if not gen_text.strip():
        st.error("Please enter text to synthesize.")
        return

    ckpt_path_p = Path(ckpt_path)
    vocab_path_p = Path(vocab_path)
    if not ckpt_path_p.exists():
        st.error(f"Checkpoint not found: {ckpt_path_p}")
        return
    if not vocab_path_p.exists():
        st.error(f"Vocab not found: {vocab_path_p}")
        return
    if use_local_vocos and not Path(vocos_dir).exists():
        st.error(f"Local vocos dir not found: {vocos_dir}")
        return

    with st.spinner("Loading model + vocoder (first run can take a while)..."):
        try:
            model, vocoder = load_resources(
                ckpt_path=str(ckpt_path_p),
                vocab_path=str(vocab_path_p),
                use_ema=use_ema,
                use_local_vocos=use_local_vocos,
                vocos_dir=str(vocos_dir),
            )
        except Exception as e:
            st.exception(e)
            return

    start = time.time()
    with st.spinner("Running inference on CPU..."):
        tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=Path(ref_audio_upload.name).suffix or ".wav")
        tmp_in.write(ref_audio_upload.getbuffer())
        tmp_in.flush()
        tmp_in.close()

        ref_audio_processed = None
        try:
            ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(
                tmp_in.name,
                ref_text,
                clip_short=clip_short,
                device=DEVICE,
            )

            final_wave, final_sample_rate, _ = infer_process(
                ref_audio_processed,
                ref_text_processed,
                gen_text,
                model,
                vocoder,
                mel_spec_type="vocos",
                device=DEVICE,
                speed=float(speed),
                nfe_step=int(nfe_step),
                cfg_strength=float(cfg_strength),
                sway_sampling_coef=float(sway_sampling_coef),
                cross_fade_duration=float(cross_fade_duration),
            )
        finally:
            try:
                os.unlink(tmp_in.name)
            except OSError:
                pass
            if ref_audio_processed:
                try:
                    os.unlink(ref_audio_processed)
                except OSError:
                    pass

    elapsed = time.time() - start
    wav_bytes = wav_bytes_from_np(final_wave, final_sample_rate)

    with output_placeholder.container():
        st.audio(wav_bytes, format="audio/wav")
        st.download_button(
            "Download WAV",
            data=wav_bytes,
            file_name="indicf5_out.wav",
            mime="audio/wav",
        )
        st.caption(f"Done in {elapsed:.1f}s on {DEVICE}. Sample rate: {final_sample_rate} Hz.")


if __name__ == "__main__":
    main()

