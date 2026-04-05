import gc
import json
import re
import textwrap

import torch
from transformers import pipeline as hf_pipeline

from config import NUM_SCENES


def run_llama(product: str, num_scenes: int) -> dict:
    print("\n" + "═" * 60)
    print("STAGE 1 │ LLaMA — generating creative brief")
    print("═" * 60)

    llm = hf_pipeline(
        "text-generation",
        model="meta-llama/Llama-3.2-1B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    system_prompt = textwrap.dedent("""
        You are a creative director writing a full brief for an AI-generated luxury product ad.
        Respond ONLY with valid JSON — no markdown, no prose, no code fences.

        Required JSON schema:
        {
          "scene_prompts": [
            "<30-50 word Mochi video prompt: subject, action, camera, lighting, mood>"
          ],
          "voiceover_lines": [
            "<1-2 short, evocative sentence read aloud for each scene>"
          ],
          "bgm_prompt": "<MusicGen text prompt, 15-25 words: instruments, tempo, mood, genre — NO vocals>",
          "bgm_tone": "<2-3 word human summary of the music mood>"
        }

        Rules:
        - scene_prompts and voiceover_lines must each have exactly {NUM} items.
        - bgm_prompt must complement all scenes, never clash.
        - voiceover must be poetic but natural when spoken aloud.
        - Photorealistic, cinematic quality throughout.
    """).replace("{NUM}", str(num_scenes))

    user_prompt = (
        f"Create a complete {num_scenes}-scene luxury ad brief for: {product}.\n"
        f"Scene ideas to inspire (you may adapt freely):\n"
        f"  1. Product in a serene natural setting, soft light, slow push-in\n"
        f"  2. Extreme close-up of texture / colour, macro, dramatic lighting\n"
        f"  3. Lifestyle moment — a hand reaching for the product, warm ambience\n"
        f"Respond with JSON only."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    raw_out = llm(messages, max_new_tokens=700)
    raw_text = raw_out[0]["generated_text"][-1]["content"]

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    clean = re.sub(r"```(?:json)?|```", "", raw_text).strip()
    match = re.search(r"\{.*\}", clean, re.DOTALL)
    if match:
        clean = match.group(0)

    try:
        brief = json.loads(clean)
    except json.JSONDecodeError:
        print("⚠  Could not parse LLaMA JSON — using fallbacks")
        brief = {}

    fallback_scenes = [
        (
            f"{product} resting on a wooden surface surrounded by fresh leaves, "
            f"soft golden light, camera slowly pushing in, shallow depth of field, "
            f"luxury product ad, cinematic, photorealistic."
        ),
        (
            f"Extreme close-up of {product} revealing its fine texture and deep green colour, "
            f"macro lens, dramatic side lighting, smooth slow zoom, ultra high resolution."
        ),
        (
            f"A hand gently lifts a cup of {product} in a warmly lit café, "
            f"steam rising, bokeh background, cinematic colour grade, slow motion."
        ),
    ]
    fallback_vo = [
        "Pure. Refined. Timeless.",
        "Every detail, a masterpiece.",
        "The moment you've been waiting for.",
    ]

    scene_prompts = brief.get("scene_prompts", [])
    if not isinstance(scene_prompts, list):
        scene_prompts = []
    scene_prompts = [p for p in scene_prompts if isinstance(p, str) and len(p) > 20]
    while len(scene_prompts) < num_scenes:
        scene_prompts.append(fallback_scenes[len(scene_prompts) % len(fallback_scenes)])
    scene_prompts = scene_prompts[:num_scenes]

    voiceover_lines = brief.get("voiceover_lines", [])
    if not isinstance(voiceover_lines, list):
        voiceover_lines = []
    voiceover_lines = [v for v in voiceover_lines if isinstance(v, str) and len(v) > 5]
    while len(voiceover_lines) < num_scenes:
        voiceover_lines.append(fallback_vo[len(voiceover_lines) % len(fallback_vo)])
    voiceover_lines = voiceover_lines[:num_scenes]

    bgm_prompt = brief.get(
        "bgm_prompt",
        "soft ambient piano with gentle strings, slow tempo, peaceful and luxurious, no drums, no vocals",
    )
    if not isinstance(bgm_prompt, str) or len(bgm_prompt) < 10:
        bgm_prompt = "soft ambient piano with gentle strings, slow tempo, peaceful and luxurious, no drums, no vocals"

    bgm_tone = brief.get("bgm_tone", "calm & luxurious")

    print(f"\n✔  Scene prompts ({len(scene_prompts)}):")
    for i, p in enumerate(scene_prompts, 1):
        print(f"   [{i}] {p[:90]}…")

    print(f"\n✔  Voiceover lines ({len(voiceover_lines)}):")
    for i, v in enumerate(voiceover_lines, 1):
        print(f"   [{i}] {v}")

    print(f"\n✔  BGM tone  : {bgm_tone}")
    print(f"   BGM prompt : {bgm_prompt[:80]}…")

    return {
        "scene_prompts": scene_prompts,
        "voiceover_lines": voiceover_lines,
        "bgm_prompt": bgm_prompt,
        "bgm_tone": bgm_tone,
    }
