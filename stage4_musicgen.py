import gc
from pathlib import Path

import numpy as np
import torch
from scipy.io.wavfile import write as wav_write
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from config import OUTDIR, BGM_TOKENS


def generate_bgm(bgm_prompt: str) -> Path:
    print("\n" + "═" * 60)
    print("STAGE 4 │ MusicGen — generating background music")
    print("═" * 60)
    print(f"   Prompt: {bgm_prompt}")

    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    inputs = processor(text=[bgm_prompt], return_tensors="pt").to(device)

    with torch.no_grad():
        audio_values = model.generate(**inputs, max_new_tokens=BGM_TOKENS)

    audio_np = audio_values[0].cpu().numpy()
    if audio_np.ndim == 1:
        audio_np = audio_np[np.newaxis, :]
    audio_np = audio_np / (np.max(np.abs(audio_np)) + 1e-8)
    audio_int16 = (audio_np * 32767).astype(np.int16)

    bgm_path = OUTDIR / "bgm.wav"
    sample_rate = model.config.audio_encoder.frame_rate * model.config.audio_encoder.hop_length
    wav_write(str(bgm_path), sample_rate, audio_int16.T)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    print(f"   ✔  BGM saved → {bgm_path}  (sample rate: {sample_rate} Hz)")
    return bgm_path
