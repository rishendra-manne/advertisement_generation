import os
from pathlib import Path

PRODUCT = os.getenv("PRODUCT", "green tea")
OUTPUT = "gt_ad_final.mp4"
OUTDIR = Path("gt_scenes")
OUTDIR.mkdir(exist_ok=True)
NUM_SCENES = 3
VIDEO_FPS = 30
NUM_FRAMES = 84
TTS_VOICE = "en-IN-PrabhatNeural"
BGM_TOKENS = 512
