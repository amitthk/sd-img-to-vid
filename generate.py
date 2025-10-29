
"""
Image-to-Video using Stable Video Diffusion (Offline Setup)

INSTALLATION:
1. Install dependencies:
    pip install diffusers torch torchvision torchaudio transformers accelerate imageio[ffmpeg] av

2. Download model to local folder:
    python -c "from diffusers import StableVideoDiffusionPipeline; import torch; pipe = StableVideoDiffusionPipeline.from_pretrained('stabilityai/stable-video-diffusion-img2vid', torch_dtype=torch.float16, variant='fp16'); pipe.save_pretrained('model_video'); print('Model saved to model_video folder')"

3. Run script (will use local model):
    ./venv/bin/python generate.py

Model size: ~5GB
Location: model_video/ folder
"""

import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import load_image, export_to_video

# ------------------ CONFIG ------------------
INPUT_IMAGE = "output_vae.png"  # Your input image
OUTPUT_VIDEO = "output_video.mp4"
NUM_FRAMES = 25  # Number of frames to generate (14-25 typical)
FPS = 7  # Frames per second
SEED = 42
# -------------------------------------------

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Loading Stable Video Diffusion model...")
# Load the SVD pipeline from local folder
pipe = StableVideoDiffusionPipeline.from_pretrained(
    "model_video",  # Load from local folder instead of downloading
    torch_dtype=dtype,
    variant="fp16" if device == "cuda" else None,
    local_files_only=True  # Only use local files
)

pipe.to(device)
pipe.enable_attention_slicing()

# Load input image
print(f"Loading input image: {INPUT_IMAGE}")
image = load_image(INPUT_IMAGE)
image = image.resize((1024, 576))  # SVD works best at this resolution

# Generate video frames
print(f"Generating {NUM_FRAMES} frames...")
generator = torch.Generator(device=device).manual_seed(SEED)

frames = pipe(
    image=image,
    num_frames=NUM_FRAMES,
    decode_chunk_size=8,  # Decode in chunks to save memory
    generator=generator
).frames[0]

# Export to video
print(f"Exporting video to {OUTPUT_VIDEO}")
export_to_video(frames, OUTPUT_VIDEO, fps=FPS)

print(f"Video saved → {OUTPUT_VIDEO}")
print(f"Duration: {NUM_FRAMES/FPS:.1f} seconds at {FPS} FPS")
