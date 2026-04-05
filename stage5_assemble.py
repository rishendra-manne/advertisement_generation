from pathlib import Path

import numpy as np
from moviepy import (
    AudioFileClip,
    CompositeAudioClip,
    VideoFileClip,
    concatenate_audioclips,
    concatenate_videoclips,
)

from config import OUTPUT, OUTDIR, VIDEO_FPS


def assemble(
    clip_paths: list[Path],
    vo_path: Path,
    bgm_path: Path,
    output: str = OUTPUT,
    bgm_volume: float = 0.25,
    vo_volume: float = 1.0,
) -> None:
    print("\n" + "═" * 60)
    print("STAGE 5 │ MoviePy — stitching final ad")
    print("═" * 60)

    clips = [VideoFileClip(str(p)) for p in clip_paths]
    video = concatenate_videoclips(clips, method="compose")
    total_duration = video.duration
    print(f"   Video duration: {total_duration:.1f}s")

    bgm_clip = AudioFileClip(str(bgm_path))
    if bgm_clip.duration < total_duration:
        repeats = int(np.ceil(total_duration / bgm_clip.duration))
        bgm_clip = concatenate_audioclips([bgm_clip] * repeats)
    bgm_clip = bgm_clip.subclipped(0, total_duration).with_volume_scaled(bgm_volume)

    vo_clip = AudioFileClip(str(vo_path)).with_volume_scaled(vo_volume)
    if vo_clip.duration > total_duration:
        vo_clip = vo_clip.subclipped(0, total_duration)

    mixed_audio = CompositeAudioClip([bgm_clip, vo_clip])
    final_video = video.with_audio(mixed_audio)

    final_video.write_videofile(
        output,
        fps=VIDEO_FPS,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile=str(OUTDIR / "temp_audio.m4a"),
        remove_temp=True,
    )

    for c in clips:
        c.close()
    bgm_clip.close()
    vo_clip.close()
    final_video.close()

    print(f"\n✅  Final ad → {output}  ({total_duration:.1f}s)")
