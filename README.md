# Galdrar Mini

A lightweight, single-file, zero-dependency local web studio for [**`sfumato-ai/tela`**](https://github.com/sfumato-ai/tela) — built for fast, linear bare-metal filmmaking on **Linux and Windows**.

<p align="center">
  <img src="docs/github-og-galdrar-mini.png" alt="Galdrar Mini — Direction, freedom, not luck. Free, open-source bare-metal local studio." width="100%" />
</p>
<p align="center">
  <em>Zero-LoRA Character Sheet → Scene Keyframe → Native 1080p Video + Audio → Live 60fps Cinema Matte Grade, 100% local on one RTX 4090.</em>
</p>

> **Independent Open-Source Companion UI (GPL-3.0):** Galdrar Mini is an unofficial companion interface from the **Galdrar Studio** family ([galdrar.is](https://galdrar.is)). It does **not** bundle `tela` or any model weights—you install [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) and MiniMax-H3 weights separately under their own licenses.

---

## Why Galdrar Mini?

Most local AI tools bury you in node spaghetti or 50-slider cockpits. **Galdrar Mini** is a single, self-contained Python stdlib file that gives `sfumato-ai/tela` an instant, linear darkroom workflow:

1. **Guided 3-Step Creation Flow (`Create` tab):**
   - **Step 1 · 16:9 Character Sheet (`5120×2880`):** Describe a character → generates a 3-view front / back / close-up studio sheet (`MiniMax-H3-Image` INT4 W4A8 + Ostris 2D VAE) and auto-assigns it to Step 2.
   - **Step 2 · First & Optional Last Frames:** Generate a First Frame locked to your Character Sheet (`<Picture 1>`), and optionally a Last Frame locked to both the Sheet and First Frame (`<Picture 2>`). Both auto-wire straight into Step 3.
   - **Step 3 · Bare-Metal FL2VA Video + Stereo Audio:** Pick any installed base or community MiniMax-H3 checkpoint, switch between **Turbo 8-Step (~3× faster)** and **Quality 25-Step**, choose `1280×704` up to native **`1920×1088` (1080p)**, optional LoRA + strength, live terminal logs, VRAM monitor, and Cancel.
2. **Live 60fps Color Grading & 35mm Film Grain (`Grade & Grain` tab):**
   - Real-time WebGL shader matching `ffmpeg`'s studio-swing YCbCr `eq` + pixel-lightness `colorbalance` + optical vignette + temporal 35mm film grain.
   - Draggable **Before / After split wipe** + **Hold Space** to flash the raw clip live.
   - Ships with **`Cinema Matte`** (softens over-contrasty AI renders into 35mm film in one click) plus *Soft Matte*, *Gentle De-AI*, *Nordic Overcast*, and *Kodak Soft Print*.
   - **`True FFmpeg Frame`** button verifies exact pixel match before exporting (`libx264`, `-pix_fmt yuv420p`, `-crf 15`, audio copied untouched).

---

## Quickstart (Linux & Windows)

### Requirements
- **Python 3.10+** — zero `pip install` needed (stdlib only)
- **[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)** (`v0.4.29+`) installed and on `PATH` (or passed via `--tela-bin`)
- **`ffmpeg`** on `PATH` (for frame checks and MP4 grade exports)
- **NVIDIA GPU** supported by `tela` (`sm_86` / `sm_89` / `sm_120` / `sm_121`) + MiniMax-H3 weights in `~/.tela/models` (or `$TELA_MODELS`)

### Run
```bash
git clone https://github.com/GaldrarStudio/galdrar-mini.git
cd galdrar-mini
python3 galdrar_mini.py
```

On Windows:
```powershell
python galdrar_mini.py
```

Open **`http://127.0.0.1:8787`** in your browser.

### Optional CLI Flags
```bash
python3 galdrar_mini.py \
  --port 8787 \
  --outputs ./outputs \
  --models ~/.tela/models \
  --tela-bin /path/to/tela
```
- Binds strictly to **`127.0.0.1`** by default.
- If a local ComfyUI instance answers on `127.0.0.1:8188`, a **Free ComfyUI VRAM** button automatically appears in the header.

### Recommended Weights (`~/.tela/models`)
- **Base stack:** `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`, `minimax_h3_video_vae_int8_convrot.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`
- **Stills (Steps 1 & 2):** `minimax-h3-image-int4.safetensors` + `ostris_h3_image_vae_fp16.safetensors`
- **Video (Step 3):** `minimax-h3-fl2va-int4.safetensors` (or any compatible MiniMax-H3 INT8 / BF16 checkpoint)
- **Turbo 8-Step mode:** `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` (from [`lightx2v/Minimax-h3-Turbo`](https://huggingface.co/lightx2v/Minimax-h3-Turbo))

---

## Want the Full Local Film Studio? → **Galdrar Studio** *(Coming Soon · One-Time Purchase)*

**Galdrar Mini** is the fast, single-file taste. When pure 2D prompting hits its wall—shifting floors, drifting camera paths, inconsistent characters across scenes, or juggling five separate tools—**Galdrar Studio** brings the whole film set into one private, offline desktop studio for **Linux & Windows**:

- **3D Stage → Cinema (*Direction, freedom, not luck*):** Pose articulated mannequins, block real 3D sets, props, and camera moves (with Start/End poses and repeating cycles), and lock video & stills directly to 3D depth and shape—no more swimming backgrounds.
- **Persistent Cast Across Shots:** Build reusable characters (face, body, clothes, voice) that carry consistently across scenes, plus one-click **2D → 3D prop creation (TRELLIS2)** straight onto your 3D Stage.
- **Multi-Model Freedom (12 GB VRAM Floor):** Runs open, commercial-friendly and SOTA models under one roof—**Krea 2, Klein, Qwen Image Edit, SDXL, LTX, MiniMax-H3, SeedVR2 HD Upscale**, and local **Ollama** prompt writing—with automatic VRAM coordination and honest hardware tiers.
- **2D Canvas + Storyboard + Cinema Finish:** Layered inpainting/outpainting/cutouts, multi-shot Storyboard export with ducking music beds & unified loudness, **Pro-Mist / Halation** optical bloom, live 60fps **Cinema Matte** grading, and 10-bit Master H.264 export.
- **100% Local. Zero Cloud. Zero Subscriptions. Own It Offline Forever.**

Watch this space at **[galdrar.is](https://galdrar.is)** (and star this repo to follow the launch!).

---

## License

- **Galdrar Mini** is free software licensed under the **GNU General Public License v3.0 or later** ([`LICENSE`](LICENSE)).
- **`sfumato-ai/tela`** is separate software distributed under the Sfumato Source-Available Community License v1.0.
- **Pretrained model weights** (MiniMax-H3, Qwen3-VL, Ostris VAE, LightX2V LoRAs) remain subject to their respective upstream licenses and regional terms.
