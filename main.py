from config import PRODUCT, NUM_SCENES, OUTPUT
from stage1_llama import run_llama
from stage2_mochi import render_scenes
from stage3_tts import generate_voiceover
from stage4_musicgen import generate_bgm
from stage5_assemble import assemble


def main():
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║     AI Video Ad Generator — End-to-End Pipeline         ║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Product  : {PRODUCT:<44} ║")
    print(f"║  Scenes   : {NUM_SCENES:<44} ║")
    print(f"║  Output   : {OUTPUT:<44} ║")
    print("╚" + "═" * 58 + "╝\n")

    brief = run_llama(PRODUCT, NUM_SCENES)
    clip_paths = render_scenes(brief["scene_prompts"])
    vo_path = generate_voiceover(brief["voiceover_lines"])
    bgm_path = generate_bgm(brief["bgm_prompt"])
    assemble(clip_paths, vo_path, bgm_path)


if __name__ == "__main__":
    main()
