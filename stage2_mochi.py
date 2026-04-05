import gc
from pathlib import Path

import torch
from diffusers import MochiPipeline
from diffusers.utils import export_to_video

from config import OUTDIR, NUM_FRAMES, VIDEO_FPS


def render_scenes(scene_prompts: list[str]) -> list[Path]:
    print("\n" + "═" * 60)
    print("STAGE 2 │ Mochi — rendering video scenes")
    print("═" * 60)

    pipe = MochiPipeline.from_pretrained("genmo/mochi-1-preview")
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()

    clip_paths = []
    for i, prompt in enumerate(scene_prompts, 1):
        path = OUTDIR / f"scene_{i:02d}.mp4"
        print(f"\nRendering scene {i}/{len(scene_prompts)} → {path.name}")
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            frames = pipe(
                prompt,
                num_frames=NUM_FRAMES,
                generator=torch.Generator(device="cuda").manual_seed(42 + i),
            ).frames[0]
        export_to_video(frames, str(path), fps=VIDEO_FPS)
        clip_paths.append(path)
        print(f"   ✔  Scene {i} saved")

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return clip_paths
