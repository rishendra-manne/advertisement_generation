import asyncio
from pathlib import Path

import edge_tts

from config import OUTDIR, TTS_VOICE


async def _tts_save(text: str, voice: str, path: str):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(path)


def generate_voiceover(voiceover_lines: list[str], voice: str = TTS_VOICE) -> Path:
    print("\n" + "═" * 60)
    print("STAGE 3 │ EdgeTTS — synthesising voiceover")
    print("═" * 60)

    full_script = "  ...  ".join(voiceover_lines)
    print(f"   Script: {full_script}")

    vo_path = str(OUTDIR / "voiceover.mp3")
    asyncio.run(_tts_save(full_script, voice, vo_path))
    print(f"   ✔  Voiceover saved → {vo_path}")
    return Path(vo_path)
