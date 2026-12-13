#!/usr/bin/env python3
# Copyright (c) 2026 Galdrar Studio
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Galdrar Mini — lightweight local web studio for sfumato-ai/tela.
# Free software under the GNU General Public License, version 3 or any later
# version. No warranty. See /LICENSE.
#
# Zero third-party Python dependencies (stdlib + external `tela` and `ffmpeg`).
# Binds strictly to 127.0.0.1 by default.
from __future__ import annotations

import argparse
import base64
import datetime
import http.server
import json
import mimetypes
import os
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8787

TURBO_8STEP_LORA = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
TURBO_8STEP_KNOTS = "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"
PIKA_REF2VA_LORA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
PIKA_REF2VA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"

ALLOWED_STILL_SIZES = {"5120x2880", "3840x2176", "2560x1440", "3552x4736", "1920x1088"}
ALLOWED_VIDEO_SIZES = {"1280x704", "1312x736", "1600x896", "1920x1088"}
ALLOWED_REF_SIZES = {"0.92mp", "1.5mp", "1600x896", "1920x1088", "1024x576", "736x1024"}
ALLOWED_FRAMES = {73, 124, 175, 243}

# Runtime configuration (resolved in main() from CLI args / env / auto-detect)
CFG: dict[str, Path | str | None] = {
    "tela_bin": None,
    "ffmpeg_bin": None,
    "models_dir": None,
    "outputs_dir": Path.cwd() / "outputs",
    "prompts_dir": Path.cwd() / ".prompts",
    "comfyui_url": "http://127.0.0.1:8188",
    "ollama_url": "http://127.0.0.1:11434",
}

_OLLAMA_LOCK = threading.Lock()
_OLLAMA_CACHE: dict = {"ts": 0.0, "available": False, "models": [], "default_model": ""}
_LAST_OLLAMA_MODEL: str = ""

_JOB_LOCK = threading.Lock()
_JOB: dict = {
    "running": False,
    "kind": None,
    "output": None,
    "started_at": None,
    "finished_at": None,
    "returncode": None,
    "error": None,
    "logs": [],
    "proc": None,
}


def _resolve_tela_bin(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_file() else None
    env_bin = os.environ.get("TELA_BIN")
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if p.is_file():
            return p
    found = shutil.which("tela")
    if found:
        return Path(found).resolve()
    home = Path.home()
    candidates = [
        home / "tela" / "bin" / ("tela.exe" if os.name == "nt" else "tela"),
        home / ".local" / "bin" / ("tela.exe" if os.name == "nt" else "tela"),
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def _resolve_models_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_dir = os.environ.get("TELA_MODELS")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    home = Path.home()
    for candidate in (home / ".tela" / "models", home / "ComfyUI" / "models"):
        if candidate.exists():
            return candidate.resolve()
    return (home / ".tela" / "models").resolve()


def _outputs_dir() -> Path:
    return Path(CFG["outputs_dir"]).resolve()


def _prompts_dir() -> Path:
    return Path(CFG["prompts_dir"]).resolve()


def _models_dir() -> Path:
    return Path(CFG["models_dir"]).resolve()


def _loras_dir() -> Path:
    return (_models_dir() / "loras").resolve()


def _diffusion_dir() -> Path:
    return (_models_dir() / "diffusion_models").resolve()


def _safe_output_file(filename: str, exts: set[str]) -> Path:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid filename")
    root = _outputs_dir()
    candidate = (root / filename).resolve()
    if candidate.parent != root or not candidate.is_file():
        raise FileNotFoundError(filename)
    if candidate.suffix.lower() not in exts:
        raise ValueError("Unsupported file type")
    return candidate


def _safe_video_path(filename: str) -> Path:
    return _safe_output_file(filename, {".mp4", ".mov", ".mkv", ".webm"})


def _safe_image_path(filename: str) -> Path:
    return _safe_output_file(filename, {".png", ".jpg", ".jpeg", ".webp"})


def _safe_lora_name(name: str) -> str | None:
    if not name or name == "none":
        return None
    if "/" in name or "\\" in name or ".." in name or ":" in name:
        raise ValueError("Invalid LoRA name")
    root = _loras_dir()
    p = (root / name).resolve()
    if p.parent != root or not p.is_file() or p.suffix.lower() != ".safetensors":
        raise FileNotFoundError(name)
    return p.name


def _safe_checkpoint_name(name: str) -> str:
    if not name or "/" in name or "\\" in name or ".." in name:
        raise ValueError("Invalid checkpoint name")
    root = _diffusion_dir()
    p = (root / name).resolve()
    if p.parent != root or not p.is_file() or p.suffix.lower() != ".safetensors":
        raise FileNotFoundError(name)
    return p.name


def _infer_dit_quant(ckpt_name: str) -> str:
    low = ckpt_name.lower()
    if "nvfp4" in low:
        return "nvfp4"
    if "int4" in low:
        return "w4a8"
    if "int8" in low:
        return "int8"
    return "bf16"


def _sanitize_slug(text: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip()).strip("_")[:48]
    return slug or fallback


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _require_tela() -> str:
    tb = CFG.get("tela_bin")
    if not tb or not Path(tb).is_file():
        raise RuntimeError(
            "tela binary not found. Install sfumato-ai/tela and put it on PATH, "
            "or launch with --tela-bin /path/to/tela."
        )
    return str(tb)


def _require_ffmpeg() -> str:
    fb = CFG.get("ffmpeg_bin")
    if not fb:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg to enable grading & export.")
    return str(fb)


def _comfyui_reachable() -> bool:
    url = str(CFG.get("comfyui_url") or "").rstrip("/")
    if not url:
        return False
    try:
        with urllib.request.urlopen(f"{url}/system_stats", timeout=0.6):
            return True
    except Exception:
        return False


def get_vram_info() -> dict:
    info: dict = {
        "gpu": "unknown",
        "free_mb": None,
        "total_mb": None,
        "comfyui": _comfyui_reachable(),
        "tela_ok": bool(CFG.get("tela_bin") and Path(CFG["tela_bin"]).is_file()),
        "ffmpeg_ok": bool(CFG.get("ffmpeg_bin")),
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        info["gpu"] = parts[0]
        info["free_mb"] = int(parts[1])
        info["total_mb"] = int(parts[2])
    except Exception:
        pass
    return info


def build_vf(params: dict) -> str:
    contrast = _clamp(params.get("contrast", 1.0), 0.4, 1.6)
    brightness = _clamp(params.get("brightness", 0.0), -0.3, 0.3)
    saturation = _clamp(params.get("saturation", 1.0), 0.0, 2.0)
    gamma = _clamp(params.get("gamma", 1.0), 0.5, 2.0)
    shadow_temp = _clamp(params.get("shadowTemp", 0.0), -0.25, 0.25)
    mid_temp = _clamp(params.get("midTemp", 0.0), -0.25, 0.25)
    grain = int(round(_clamp(params.get("grain", 0), 0, 15)))
    vignette = _clamp(params.get("vignette", 0.0), 0.0, 1.0)

    parts = [
        f"eq=contrast={contrast:.3f}:brightness={brightness:.3f}"
        f":saturation={saturation:.3f}:gamma={gamma:.3f}"
    ]
    if abs(shadow_temp) > 0.001 or abs(mid_temp) > 0.001:
        rs = shadow_temp
        bs = -shadow_temp
        rm = mid_temp
        bm = -mid_temp
        parts.append(
            f"colorbalance=rs={rs:.3f}:bs={bs:.3f}:rm={rm:.3f}:bm={bm:.3f}"
        )
    if vignette > 0.005:
        angle = 0.62 * vignette
        parts.append(f"vignette=angle={angle:.3f}")
    if grain > 0:
        parts.append(f"noise=alls={grain}:allf=t+u")
    return ",".join(parts)


def _run_tela_job(kind: str, cmd: list[str], out_name: str) -> None:
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with _JOB_LOCK:
            _JOB["proc"] = proc
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", line).rstrip("\r\n")
            if not clean:
                continue
            with _JOB_LOCK:
                _JOB["logs"].append(clean)
                if len(_JOB["logs"]) > 200:
                    _JOB["logs"] = _JOB["logs"][-200:]
        rc = proc.wait()
        with _JOB_LOCK:
            _JOB["returncode"] = rc
            _JOB["running"] = False
            _JOB["finished_at"] = time.time()
            _JOB["proc"] = None
            if rc != 0:
                _JOB["error"] = f"tela exited with code {rc}"
    except Exception as exc:
        with _JOB_LOCK:
            _JOB["running"] = False
            _JOB["finished_at"] = time.time()
            _JOB["proc"] = None
            _JOB["returncode"] = -1
            _JOB["error"] = str(exc)


def start_tela_job(kind: str, cmd: list[str], out_name: str) -> None:
    _unload_ollama_best_effort()
    with _JOB_LOCK:
        if _JOB["running"]:
            raise RuntimeError("A tela render is already running. Cancel or wait for it first.")
        _JOB.update(
            {
                "running": True,
                "kind": kind,
                "output": out_name,
                "started_at": time.time(),
                "finished_at": None,
                "returncode": None,
                "error": None,
                "logs": [f"$ {' '.join(cmd)}"],
                "proc": None,
            }
        )
    t = threading.Thread(target=_run_tela_job, args=(kind, cmd, out_name), daemon=True)
    t.start()


def cancel_tela_job() -> bool:
    with _JOB_LOCK:
        proc = _JOB.get("proc")
        if not _JOB["running"] or proc is None:
            return False
        _JOB["logs"].append("[cancelled by user]")
    try:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
    except Exception:
        pass
    return True


def job_snapshot() -> dict:
    with _JOB_LOCK:
        elapsed = None
        if _JOB["started_at"] is not None:
            end = _JOB["finished_at"] or time.time()
            elapsed = round(end - _JOB["started_at"], 1)
        return {
            "running": _JOB["running"],
            "kind": _JOB["kind"],
            "output": _JOB["output"],
            "elapsed": elapsed,
            "returncode": _JOB["returncode"],
            "error": _JOB["error"],
            "logs": list(_JOB["logs"][-60:]),
        }


# ======================== LOCAL OLLAMA VISION DIRECTOR ========================

SYS_PROMPT_SHEET = """You are a lead character designer and costume director writing ONE English prompt for MiniMax H3-Image (a 5120x2880 photorealistic 16:9 image model).

TASK: Turn the user's rough character idea into a rock-solid 16:9 three-view studio turnaround character sheet prompt that locks identity for downstream cinema shots.

MANDATORY STRUCTURE:
- Start with: Wide 16:9 studio character sheet on a neutral mid-grey seamless backdrop, three cleanly separated side-by-side views of the exact same person: left full-body front view standing naturally, center full-body back view, right tight head-and-shoulders portrait.
- Specify concrete, repeatable visual anchors across all three views: approximate age, facial structure, eyes, skin texture and natural weathering, hair color/length/texture, distinctive scars/jewelry/props, and exact layered garments with real fabrics, seams, hardware, wear, and footwear.
- End with clean reference lighting: even diffused softbox studio lighting, neutral color balance, 85mm medium-format lens, natural skin pores and fabric grain, matte low-contrast exposure.

STRICT RULES:
- Output ONLY the final prompt as one cohesive English paragraph (110-175 words). No markdown, no quotes, no preamble, no bullet lists.
- Never use empty quality buzzwords (no "masterpiece", "8k", "ultra-detailed", "photorealistic", "trending", "cinematic"). Use real physical materials, textures, tailoring, and anatomy instead.
- Never add dramatic colored gels, busy backgrounds, or action poses that pollute reference extraction."""

SYS_PROMPT_FIRST_FRAME = """You are a director of photography writing ONE English prompt for MiniMax H3-Image (a high-resolution 35mm cinema still model).

TASK: Turn the user's rough scene idea into a grounded opening film keyframe.
- If a Character Sheet image is attached, examine it carefully. Refer to the character strictly as <Picture 1> (e.g. "the subject from <Picture 1>"), and preserve the EXACT face, age, hair, build, and clothing actually visible in <Picture 1> unless the user explicitly requests a costume change. Never contradict visible sheet details.
- If NO reference image is attached, establish the subject clearly and concisely.

CRAFT DIRECTIVES:
- Open with visual style, shot scale, camera height, and lens (e.g. "35mm live-action film still, medium-wide shot at eye level on a 35mm spherical lens...").
- Place the subject in a concrete physical pose and gaze direction caught mid-moment (not staring blankly at the lens unless requested).
- Describe real foreground, midground, and background architecture, ground surface materials (wet asphalt, worn concrete, timber deck, gravel), weather, and practical or natural light sources with direction and color temperature.
- Specify soft natural filmic exposure with gentle shadow roll-off and rich midtone texture (never crushed pure black or glossy HDR plastic).

STRICT RULES:
- Output ONLY the final prompt as one cohesive English paragraph (100-170 words). No markdown, no preamble, no labels, no buzzwords ("masterpiece", "8k", "hyperrealistic").
- If <Picture 1> is attached, you MUST include the exact token <Picture 1> in the prompt."""

SYS_PROMPT_LAST_FRAME = """You are a director of photography designing the CLOSING KEYFRAME for a continuous 3-10 second single-shot video (FL2VA) using MiniMax H3-Image.

INPUTS YOU MAY SEE:
- <Picture 1>: Character Sheet (subject identity, face, hair, outfit).
- <Picture 2>: First Frame (exact location, ground surface, background architecture, camera lens, lighting, weather, and color palette).

TASK: Read every visible detail of the attached images and write ONE English prompt for the ending frame of the SAME continuous shot.
- Lock identity strictly to <Picture 1> (exact face, hair, clothing) and lock the world strictly to <Picture 2> (same location, exact floor/ground material, same background elements, same lighting direction/color temperature, same lens aesthetic).
- Advance ONLY what physically happens over 3-10 seconds: the character's new position, body posture, head turn, facial expression, hand/prop state, and any subtle camera push-in, pull-out, or angle shift.
- Ensure the end state is physically reachable from <Picture 2> in one smooth shot (never teleport locations or switch time of day unless the user explicitly asks for it).

STRICT RULES:
- Output ONLY the final prompt as one cohesive English paragraph (100-165 words). No markdown, no preamble, no buzzwords.
- When both images are attached, you MUST explicitly reference both <Picture 1> and <Picture 2> in the prompt. When only <Picture 1> is attached, reference <Picture 1>."""


def _build_video_system_prompt(mode: str, duration_s: float, audio: str) -> str:
    dur_str = f"{duration_s:.2f}"
    if mode == "fl2va":
        header_rule = (
            f"LINE 1 MUST BE THIS EXACT ALIGNMENT LINE (verbatim, followed by ONE blank line):\n"
            f"How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the {dur_str}-second mark of the target video."
        )
        motion_rule = (
            "- Picture 1 is the EXACT opening frame at 0.00s and Picture 2 is the EXACT closing frame at "
            f"{dur_str}s. Inspect BOTH images closely.\n"
            "- Write ONE continuous shot ([Shot 1]) unless the user explicitly asks for a cut.\n"
            "- DO NOT write two static image descriptions. Describe the continuous physical motion path from Picture 1 -> observable intermediate movements and shifting weight/gaze/props -> progressively narrowing gap -> settling into the exact pose, framing, and composition of Picture 2."
        )
    elif mode == "i2va":
        header_rule = (
            "LINE 1 MUST BE THIS EXACT ALIGNMENT LINE (verbatim, followed by ONE blank line):\n"
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
        )
        motion_rule = (
            "- <Picture 1> is the EXACT opening frame at 0.00s. Inspect it closely.\n"
            "- Begin [Shot 1] by anchoring to the real style, subject, clothing, ground surface, props, and framing actually visible in <Picture 1> (never invent conflicting materials or outfits), then develop forward cleanly through action onset -> continuous motion -> closing reaction within "
            f"{dur_str} seconds."
        )
    else:
        header_rule = "NO alignment header line. Start directly with integrated_multimodal_description:."
        motion_rule = (
            f"- Build a complete, grounded {dur_str}-second audiovisual timeline from text with clear visual style, concrete subjects, physical setting, lighting, actions, and camera motion."
        )

    if audio == "none":
        audio_rule = (
            "- Audio is set to SILENT. Write `overall_soundscape: N/A` and `non_diegetic_music: N/A`, and include no spoken dialogue."
        )
    else:
        audio_rule = (
            "- DIALOGUE: Only include spoken dialogue if the user provided spoken words or asked for speech. If they did, assign speaker ID `(S1)` (with concise voice timbre/pitch/pace outside `<d>`) and put the EXACT verbatim words inside `<d>[English] ...</d>` (or the original language tag). Never invent random speech if the user did not ask for dialogue.\n"
            "- overall_soundscape: 1-3 concrete English sentences in one paragraph summarizing ambient sound, weather, footsteps, fabric/prop foley, and breathing across the clip. Never repeat dialogue or background music here.\n"
            "- non_diegetic_music: 1-2 sentences describing instrumentation, tempo, and dynamic arc (no abstract mood clichés), OR `N/A` if pure natural environmental sound fits better."
        )

    return f"""You are a film director compiling a native MiniMax H3 video+audio prompt (duration: {dur_str} seconds).

EXACT OUTPUT FORMAT (follow verbatim, no markdown code fences, no commentary):
{header_rule}

integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...

RULES FOR integrated_multimodal_description:
- Start `[Shot 1]` with style and framing derived from the visual input (e.g. `[Shot 1] Live-action, cinematic, ...`).
{motion_rule}
- GROUNDING: Describe ONLY surfaces, clothing, props, weather, and lighting that match the attached image(s). Never hallucinate details that contradict the pixels.
- CAMERA VOCABULARY: Write camera movement naturally inside the prose using H3 motion verbs (`pushes in`, `pulls out`, `pans left/right`, `trucks left/right`, `tilts up/down`, `pedestals up/down`, `arcs around`, `tracks`, `holds a static shot`, `slight handheld shake`) plus optional `with small/large amplitude` and `at slow/fast speed`. Never stack buzzwords at the end.
- Keep pacing physically realistic for {dur_str} seconds (roughly 95-160 words for integrated_multimodal_description).

RULES FOR AUDIO:
{audio_rule}"""


def _build_ref2va_system_prompt(ref_count: int, duration_s: float, audio: str) -> str:
    dur_str = f"{duration_s:.2f}"
    if audio == "none":
        audio_rule = (
            "- Audio is set to SILENT. Write `overall_soundscape: N/A` and `non_diegetic_music: N/A`, and include no spoken dialogue."
        )
    else:
        audio_rule = (
            "- DIALOGUE: Only include spoken dialogue if the user provided spoken words or asked for speech. When a referenced subject speaks, write `<Subject 1> (S1)` (with concise voice timbre/pace outside `<d>`) and put the exact words inside `<d>[English] ...</d>`. Never write `(S1)` inside `retention_analysis`.\n"
            "- overall_soundscape: 1-3 concrete English sentences summarizing ambient sound, weather, footsteps, and foley across the clip.\n"
            "- non_diegetic_music: 1-2 sentences describing instrumentation, tempo, and dynamic arc, OR `N/A` if pure natural environmental sound fits better."
        )

    if ref_count >= 3:
        pic_rule = (
            "- <Picture 1> is the Character Sheet -> define `<Subject 1>` from `<Picture 1>` (exact face, hair, build, and clothing).\n"
            "- <Picture 2> is the Scene / Opening Frame Reference -> define `<Subject 2>` (the environment/lighting/lens from `<Picture 2>`) and/or note `<Picture 2>` as the opening composition anchor of `[Shot 1]`.\n"
            "- <Picture 3> is an Additional / Closing Beat Reference -> cite `<Picture 3>` naturally (e.g. closing pose/prop/environment cue or `<Subject 3>`)."
        )
    elif ref_count == 2:
        pic_rule = (
            "- <Picture 1> is the Character Sheet -> define `<Subject 1>` from `<Picture 1>` (exact face, hair, build, and clothing).\n"
            "- <Picture 2> is the Scene / Opening Frame Reference -> define `<Subject 2>` for its setting, lighting, and camera framing, and anchor `[Shot 1]` opening to `<Picture 2>` (`the shot begins from <Picture 2>` or inside `<Subject 2>`)."
        )
    else:
        pic_rule = (
            "- <Picture 1> is the Character Sheet / Subject Reference -> define `<Subject 1>` from `<Picture 1>` (exact face, eyes, hair, build, and clothing visible in `<Picture 1>`)."
        )

    return f"""You are a film director compiling a native MiniMax H3 Full-Reference (Ref2VA) video+audio prompt (duration: {dur_str} seconds).

EXACT SIX-SECTION OUTPUT FORMAT (follow verbatim, in this exact order, no markdown code fences, no commentary):
subject_definitions:
...

summary:
[reference generation] ...

retention_analysis:
...

detailed_description:
<1-2 sentences establishing visual style, lens, and lighting.>
[Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...

RULES:
{pic_rule}
- Keep every label (`<Subject 1>`, `<Picture 1>`, `<Picture 2>`, etc.) 100% consistent across `subject_definitions`, `summary`, `retention_analysis`, and `detailed_description`.
- In `retention_analysis`, state `fully_preserved` for `<Subject 1>`'s face, identity, hair, and outfit from `<Picture 1>` (and how `<Picture 2>` / `<Picture 3>` are preserved or anchored).
- In `detailed_description`, write concrete, physically grounded motion, expressions, lighting, and H3 camera movement verbs (`pushes in`, `pulls out`, `pans left/right`, `trucks left/right`, `arcs around`, `tracks`, `holds a static shot`, `slight handheld shake`) sized realistically for {dur_str} seconds (~140-230 words).
- GROUNDING: Describe ONLY appearance, clothing, props, surfaces, and lighting consistent with the attached reference image(s). Never contradict visible pixels.

RULES FOR AUDIO:
{audio_rule}"""


def _ollama_base() -> str:
    return str(CFG.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")


def _ollama_http(path: str, payload: dict | None = None, timeout: float = 5.0) -> dict:
    url = f"{_ollama_base()}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
        return json.loads(raw) if raw.strip() else {}


def _model_rank(m: dict) -> tuple:
    name = m["name"].lower()
    vision = m["vision"]
    size_gb = m["size_gb"]
    # Prefer proven vision-grounded models: qwen3.5-9b (sharpest pixel grounding)
    # -> gemma4:e4b (ultra-fast 3s, ~3.1 GB VRAM) -> other vision models -> text-only.
    pref = 6
    if vision and name.startswith("qwen3.5-9b:"):
        pref = 0
    elif vision and "qwen3.5-9b" in name:
        pref = 1
    elif vision and name.startswith("gemma4:"):
        pref = 2
    elif vision and "qwen3.5" in name or (vision and "qwen2.5-vl" in name):
        pref = 3
    elif vision and "abliterated" not in name:
        pref = 4
    elif vision:
        pref = 5
    return (0 if vision else 1, pref, abs(size_gb - 8.0), name)


def ollama_list_models(force: bool = False) -> dict:
    now = time.time()
    with _OLLAMA_LOCK:
        if not force and (now - _OLLAMA_CACHE["ts"]) < 15.0:
            return {
                "available": _OLLAMA_CACHE["available"],
                "models": list(_OLLAMA_CACHE["models"]),
                "default_model": _OLLAMA_CACHE["default_model"],
                "url": _ollama_base(),
            }
    try:
        tags = _ollama_http("/api/tags", timeout=2.0)
        models = []
        for entry in tags.get("models", []):
            name = entry.get("name") or ""
            if not name:
                continue
            size_gb = round(float(entry.get("size", 0)) / 1e9, 1)
            caps: list[str] = []
            try:
                info = _ollama_http("/api/show", {"name": name}, timeout=2.0)
                caps = list(info.get("capabilities") or [])
            except Exception:
                pass
            if not caps:
                # Fallback heuristic if older Ollama lacks capabilities field
                low = name.lower()
                caps = ["completion"]
                if any(k in low for k in ("vl", "vision", "llava", "gemma4", "gemma-4", "qwen3.5", "minicpm")):
                    caps.append("vision")
            models.append(
                {
                    "name": name,
                    "size_gb": size_gb,
                    "vision": "vision" in caps,
                    "thinking": "thinking" in caps,
                    "capabilities": caps,
                }
            )
        models.sort(key=_model_rank)
        default_model = models[0]["name"] if models else ""
        with _OLLAMA_LOCK:
            _OLLAMA_CACHE.update(
                {"ts": now, "available": True, "models": models, "default_model": default_model}
            )
        return {"available": True, "models": models, "default_model": default_model, "url": _ollama_base()}
    except Exception as exc:
        with _OLLAMA_LOCK:
            _OLLAMA_CACHE.update({"ts": now, "available": False, "models": [], "default_model": ""})
        return {"available": False, "models": [], "default_model": "", "url": _ollama_base(), "error": str(exc)}


def ollama_unload_model(model: str | None = None) -> bool:
    global _LAST_OLLAMA_MODEL
    target = model or _LAST_OLLAMA_MODEL
    if not target:
        return False
    unloaded = False
    for endpoint, payload in (
        ("/api/chat", {"model": target, "messages": [], "keep_alive": 0}),
        ("/api/generate", {"model": target, "prompt": "", "keep_alive": 0}),
    ):
        try:
            _ollama_http(endpoint, payload, timeout=3.0)
            unloaded = True
            break
        except Exception:
            continue
    if target == _LAST_OLLAMA_MODEL:
        _LAST_OLLAMA_MODEL = ""
    return unloaded


def _unload_ollama_best_effort() -> None:
    if _LAST_OLLAMA_MODEL:
        ollama_unload_model(_LAST_OLLAMA_MODEL)


def _encode_vision_image(path: Path) -> str:
    """Downscale huge stills to <=1024px JPEG in memory via ffmpeg so vision LLMs read them in <100ms."""
    ff = CFG.get("ffmpeg_bin")
    if ff:
        try:
            cmd = [
                str(ff), "-v", "error", "-i", str(path),
                "-vf", "scale='min(1024,iw)':-2",
                "-vframes", "1", "-q:v", "4",
                "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=15)
            if proc.returncode == 0 and proc.stdout:
                return base64.b64encode(proc.stdout).decode("ascii")
        except Exception:
            pass
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _clean_llm_output(text: str) -> str:
    out = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if out.startswith("```"):
        out = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", out)
        out = re.sub(r"\s*```$", "", out)
    out = out.strip()
    if len(out) >= 2 and out[0] == out[-1] and out[0] in ('"', "'"):
        out = out[1:-1].strip()
    return out


def _ensure_h3_video_header(text: str, mode: str, duration_s: float) -> str:
    if mode == "t2va":
        return text
    dur_str = f"{duration_s:.2f}"
    if mode == "fl2va":
        expected = (
            f"How the reference pictures align with the target video — "
            f"Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
            f"Picture 2 (from Shot 1) aligns with the {dur_str}-second mark of the target video."
        )
    else:
        expected = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    idx = text.find("integrated_multimodal_description:")
    if idx != -1:
        body = text[idx:].strip()
        return f"{expected}\n\n{body}"
    return f"{expected}\n\n{text}"


def ollama_direct_prompt(body: dict) -> dict:
    global _LAST_OLLAMA_MODEL
    mode = str(body.get("mode") or "").strip()
    if mode not in {"sheet", "first_frame", "last_frame", "video"}:
        raise ValueError(f"Unsupported direct mode: {mode}")

    status = ollama_list_models()
    if not status["available"] or not status["models"]:
        raise RuntimeError(f"Ollama is not reachable at {_ollama_base()} or has no models installed.")

    model = str(body.get("model") or status["default_model"]).strip()
    meta = next((m for m in status["models"] if m["name"] == model), None)
    has_vision = bool(meta["vision"]) if meta else False
    has_thinking = bool(meta["thinking"]) if meta else False

    idea = str(body.get("idea") or "").strip()
    unload_after = bool(body.get("unload_after", True))
    frames = int(body.get("frames") or 124)
    duration_s = frames / 24.0
    audio = str(body.get("audio") or "generate")
    if audio not in {"generate", "none"}:
        audio = "generate"

    images_b64: list[str] = []
    ref1_name = body.get("ref1") or None
    ref2_name = body.get("ref2") or None
    ref3_name = body.get("ref3") or None
    video_mode = str(body.get("video_mode") or "fl2va").strip().lower()
    if video_mode not in {"fl2va", "ref2va"}:
        video_mode = "fl2va"
    if has_vision:
        for rn in (ref1_name, ref2_name, ref3_name):
            if rn:
                images_b64.append(_encode_vision_image(_safe_image_path(str(rn))))

    vid_mode = "t2va"
    if mode == "sheet":
        if not idea:
            raise ValueError("Type a brief character idea first (even 4-5 words is enough).")
        sys_prompt = SYS_PROMPT_SHEET
        user_msg = f"Character idea:\n{idea}\n\nWrite the finished 16:9 character sheet prompt now."
        temp = 0.65
    elif mode == "first_frame":
        if not idea:
            raise ValueError("Type a brief First Frame scene idea first.")
        sys_prompt = SYS_PROMPT_FIRST_FRAME
        ref_note = (
            "Attached image is <Picture 1> (the Character Sheet). Preserve the subject's exact face, hair, and clothing."
            if ref1_name and images_b64
            else ("Use <Picture 1> to refer to the character from the selected Character Sheet." if ref1_name else "No character sheet attached.")
        )
        user_msg = f"{ref_note}\n\nScene idea:\n{idea}\n\nWrite the finished First Frame cinema still prompt now."
        temp = 0.6
    elif mode == "last_frame":
        if not idea:
            raise ValueError("Type a brief closing beat idea for the Last Frame first.")
        sys_prompt = SYS_PROMPT_LAST_FRAME
        if ref1_name and ref2_name:
            ref_note = (
                "Image 1 is <Picture 1> (Character Sheet). Image 2 is <Picture 2> (First Frame — match its exact location, ground surface, lighting, and camera lens)."
                if len(images_b64) >= 2
                else "Reference <Picture 1> for the character identity and <Picture 2> for the First Frame's location, lighting, and lens."
            )
        elif ref1_name:
            ref_note = "Image 1 is <Picture 1> (Character Sheet). Preserve exact identity."
        else:
            ref_note = "No reference images attached."
        user_msg = f"{ref_note}\n\nClosing beat idea:\n{idea}\n\nWrite the finished Last Frame cinema still prompt now."
        temp = 0.55
    else:
        if video_mode == "ref2va":
            ref_list = [rn for rn in (ref1_name, ref2_name, ref3_name) if rn]
            if not ref_list:
                raise ValueError("Select at least one Reference Image (e.g. Character Sheet) for Ref2VA mode.")
            if not idea:
                raise ValueError("Type a brief video action/camera idea first for Ref2VA.")
            vid_mode = "ref2va"
            sys_prompt = _build_ref2va_system_prompt(len(ref_list), duration_s, audio)
            role_notes = []
            if len(ref_list) >= 1:
                role_notes.append("Image 1 is <Picture 1> (Character Sheet / primary subject identity).")
            if len(ref_list) >= 2:
                role_notes.append("Image 2 is <Picture 2> (Scene / opening frame composition & lighting anchor).")
            if len(ref_list) >= 3:
                role_notes.append("Image 3 is <Picture 3> (Additional / closing beat reference).")
            ctx = " ".join(role_notes)
            if not images_b64:
                ctx += " (Text-only LLM: keep labels exact.)"
            user_msg = (
                f"{ctx}\nTarget duration: {duration_s:.2f} seconds ({frames} frames at 24fps).\n"
                f"Audio mode: {audio}.\n\nDirector's note:\n{idea}\n\n"
                "Compile the final six-section MiniMax H3 Ref2VA prompt now."
            )
            temp = 0.5
        else:
            vid_mode = "fl2va" if (ref1_name and ref2_name) else ("i2va" if ref1_name else "t2va")
            if not idea and vid_mode != "fl2va":
                raise ValueError("Type a brief video action/camera idea first (or attach both First & Last Frames).")
            sys_prompt = _build_video_system_prompt(vid_mode, duration_s, audio)
            if vid_mode == "fl2va":
                ctx = (
                    "Image 1 is Picture 1 (exact 0.00s First Frame). Image 2 is Picture 2 (exact "
                    f"{duration_s:.2f}s Last Frame). Inspect both frames carefully and bridge them smoothly in one continuous shot."
                    if len(images_b64) >= 2
                    else f"Picture 1 is the 0.00s First Frame and Picture 2 is the {duration_s:.2f}s Last Frame."
                )
            elif vid_mode == "i2va":
                ctx = (
                    "Image 1 is <Picture 1> (exact 0.00s First Frame). Anchor strictly to what is visible in it."
                    if images_b64
                    else "<Picture 1> is the 0.00s First Frame."
                )
            else:
                ctx = "No keyframes attached (pure T2VA)."
            beat = idea if idea else "Create a natural, physically grounded motion and subtle cinematic camera move bridging Picture 1 to Picture 2."
            user_msg = f"{ctx}\nTarget duration: {duration_s:.2f} seconds ({frames} frames at 24fps).\nAudio mode: {audio}.\n\nDirector's note:\n{beat}\n\nCompile the final MiniMax H3 prompt now."
            temp = 0.5

    user_payload: dict = {"role": "user", "content": user_msg}
    if images_b64:
        user_payload["images"] = images_b64

    chat_req: dict = {
        "model": model,
        "stream": False,
        "keep_alive": 0 if unload_after else "5m",
        "messages": [
            {"role": "system", "content": sys_prompt},
            user_payload,
        ],
        "options": {
            "temperature": temp,
            "num_predict": 1000 if vid_mode == "ref2va" else 700,
        },
    }
    if has_thinking:
        chat_req["think"] = False

    t0 = time.time()
    resp = _ollama_http("/api/chat", chat_req, timeout=120.0)
    elapsed = round(time.time() - t0, 1)
    if unload_after:
        ollama_unload_model(model)
        _LAST_OLLAMA_MODEL = ""
    else:
        _LAST_OLLAMA_MODEL = model

    raw_text = (resp.get("message") or {}).get("content") or ""
    cleaned = _clean_llm_output(raw_text)
    if not cleaned:
        raise RuntimeError("Ollama returned an empty response. Try another model or check Ollama logs.")
    if mode == "video" and vid_mode != "ref2va":
        cleaned = _ensure_h3_video_header(cleaned, vid_mode, duration_s)

    return {
        "ok": True,
        "prompt": cleaned,
        "model": model,
        "used_vision": bool(images_b64),
        "vision_images": len(images_b64),
        "seconds": elapsed,
        "unloaded": unload_after,
    }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Galdrar Mini — Bare-Metal Film &amp; Grade Studio</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='64' x2='0' y2='456' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0' stop-color='%23e6c27f'/%3E%3Cstop offset='0.5' stop-color='%23d4a359'/%3E%3Cstop offset='1' stop-color='%23b07a35'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='100' height='100' rx='22' fill='%2312100b'/%3E%3Cg transform='translate(3.5 13.3) scale(0.145)'%3E%3Cpath fill='url(%23g)' d='M 50 288 C 128 352 222 303 294 342 C 319 355 331 342 349 314 C 414 210 550 188 580 64 C 615 135 560 202 487 241 C 535 226 571 202 592 167 C 584 341 408 325 312 456 C 241 384 121 462 68 366 C 102 380 136 377 170 364 C 100 371 45 348 50 288 Z'/%3E%3C/g%3E%3C/svg%3E" />
<style>
  :root {
    color-scheme: dark;
    --bg: #0c0d10;
    --panel: #15171c;
    --panel2: #1d2027;
    --border: #2a2e38;
    --text: #eaecef;
    --muted: #9399a8;
    --accent: #d4a359;
    --accent-dim: rgba(212, 163, 89, 0.16);
    --danger: #d9534f;
    --ok: #7ee081;
  }
  * { box-sizing: border-box; }
  ::-webkit-scrollbar { width: 9px; height: 9px; }
  ::-webkit-scrollbar-track { background: #0b0c0f; }
  ::-webkit-scrollbar-thumb {
    background: #2b2f3a;
    border-radius: 999px;
    border: 2px solid #0b0c0f;
  }
  ::-webkit-scrollbar-thumb:hover { background: rgba(212, 163, 89, 0.65); }
  ::-webkit-scrollbar-thumb:active { background: var(--accent); }
  ::-webkit-scrollbar-corner { background: #0b0c0f; }
  @supports not selector(::-webkit-scrollbar) {
    * { scrollbar-width: thin; scrollbar-color: #2b2f3a #0b0c0f; }
  }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .brand {
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--accent);
    text-transform: uppercase;
    font-size: 12px;
  }
  .tabs { display: flex; gap: 6px; }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 6px 14px;
    font: inherit;
    font-weight: 600;
    cursor: pointer;
  }
  .tab-btn.active {
    background: var(--accent-dim);
    border-color: var(--accent);
    color: var(--accent);
  }
  .spacer { flex: 1; }
  .vram-pill {
    font-size: 12px;
    color: var(--muted);
    background: var(--panel2);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }
  .vram-pill.low { border-color: var(--danger); color: #ff9c9c; }
  .site-promo {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--muted);
    text-decoration: none;
    background: rgba(212, 163, 89, 0.06);
    border: 1px solid rgba(212, 163, 89, 0.28);
    padding: 4px 11px;
    border-radius: 999px;
    transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
    white-space: nowrap;
  }
  .site-promo strong { color: #e2b874; font-weight: 600; }
  .site-promo:hover {
    border-color: var(--accent);
    background: var(--accent-dim);
    color: var(--text);
  }
  select, button, input[type="text"], input[type="number"], textarea {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font: inherit;
  }
  textarea { width: 100%; resize: vertical; line-height: 1.45; }
  button { cursor: pointer; }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button.primary {
    background: var(--accent);
    color: #101114;
    border-color: var(--accent);
    font-weight: 600;
  }
  button.danger {
    background: rgba(217, 83, 79, 0.16);
    border-color: var(--danger);
    color: #ff9b98;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  main { flex: 1; min-height: 0; display: flex; }
  .view { display: none; flex: 1; min-height: 0; }
  .view.active { display: grid; }

  #createView { grid-template-columns: 440px 1fr; }
  .create-left {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 14px 16px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card {
    background: #121418;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    gap: 8px;
  }
  .field { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  .field label { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .field select, .field input[type="text"], .field input[type="number"] {
    width: 100%;
    min-width: 0;
    max-width: 100%;
    text-overflow: ellipsis;
  }
  .grid2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; }
  .create-right {
    display: flex;
    flex-direction: column;
    padding: 14px 16px;
    gap: 12px;
    min-width: 0;
    overflow: hidden;
  }
  .preview-box {
    flex: 1;
    min-height: 220px;
    background: #07080a;
    border: 1px solid var(--border);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    overflow: hidden;
  }
  .preview-box img, .preview-box video { max-width: 100%; max-height: 100%; display: block; }
  .preview-actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .log-box {
    height: 135px;
    background: #0a0b0d;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    font: 11px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #b7becb;
    overflow-y: auto;
    white-space: pre-wrap;
  }
  .gallery-strip { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 6px; flex-shrink: 0; }
  .thumb {
    width: 124px;
    flex-shrink: 0;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    cursor: pointer;
    display: flex;
    flex-direction: column;
  }
  .thumb:hover { border-color: var(--accent); }
  .thumb.selected { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .thumb img { width: 100%; height: 70px; object-fit: cover; display: block; background: #000; }
  .thumb .tname { font-size: 10px; padding: 4px 5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pill-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .mini-btn { font-size: 11px; padding: 3px 8px; }
  .direct-btn {
    font-size: 11px;
    padding: 3px 9px;
    background: var(--accent-dim);
    border-color: rgba(212, 163, 89, 0.55);
    color: var(--accent);
    font-weight: 600;
  }
  .direct-btn:hover:not(:disabled) {
    background: rgba(212, 163, 89, 0.28);
    border-color: var(--accent);
  }
  .llm-bar {
    background: var(--panel);
    border: 1px solid rgba(212, 163, 89, 0.28);
    border-radius: 8px;
    padding: 10px 12px;
    display: none;
    flex-direction: column;
    gap: 8px;
  }
  .llm-bar.visible { display: flex; }
  .llm-row { display: flex; gap: 8px; align-items: center; min-width: 0; }
  .llm-row select { flex: 1; min-width: 0; font-size: 12px; }
  .llm-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11px; color: var(--muted); }
  .llm-meta label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; color: var(--muted); }
  .field-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; }

  #gradeView { grid-template-columns: 1fr 350px; }
  .stage { display: flex; flex-direction: column; padding: 14px 16px; gap: 10px; min-width: 0; }
  .topbar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .viewport {
    position: relative;
    flex: 1;
    background: #07080a;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
  }
  canvas#gl { max-width: 100%; max-height: 100%; display: block; }
  img#trueFrame { position: absolute; max-width: 100%; max-height: 100%; display: none; pointer-events: none; }
  .wipe-line { position: absolute; top: 0; bottom: 0; width: 2px; background: rgba(212,163,89,0.85); pointer-events: none; display: none; }
  .badge {
    position: absolute; top: 10px; left: 12px;
    background: rgba(0,0,0,0.68); color: #ddd;
    padding: 3px 8px; border-radius: 4px; font-size: 11px; pointer-events: none;
  }
  .badge.right { left: auto; right: 12px; color: var(--accent); }
  .transport { display: flex; align-items: center; gap: 10px; }
  .transport input[type="range"] { flex: 1; accent-color: var(--accent); }
  .time { font-variant-numeric: tabular-nums; color: var(--muted); min-width: 86px; text-align: right; }
  .sidebar {
    background: var(--panel);
    border-left: 1px solid var(--border);
    padding: 14px 16px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  h3 { margin: 0 0 8px 0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .presets { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .presets button { font-size: 12px; padding: 6px 8px; text-align: left; }
  .presets button.active { background: var(--accent-dim); border-color: var(--accent); color: var(--accent); }
  .slider-row { display: grid; grid-template-columns: 1fr 52px; gap: 4px 8px; align-items: center; margin-bottom: 8px; }
  .slider-row label { color: var(--text); font-size: 12px; }
  .slider-row .val { text-align: right; font-variant-numeric: tabular-nums; color: var(--accent); font-size: 12px; }
  .slider-row input[type="range"] { grid-column: 1 / -1; width: 100%; accent-color: var(--accent); margin: 0; }
  .cmd-box {
    background: #101215; border: 1px solid var(--border); border-radius: 6px;
    padding: 8px; font: 11px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #c8cdd6; word-break: break-all; max-height: 86px; overflow-y: auto;
  }
  .status { font-size: 12px; color: var(--muted); min-height: 18px; }
  .status.ok { color: var(--ok); }
  .status.err { color: #ff7b7b; }
  .row-btns { display: flex; gap: 8px; }
  .row-btns button { flex: 1; }
  .hint { font-size: 11px; color: var(--muted); }
</style>
</head>
<body>
  <header>
    <span class="brand" style="display:inline-flex;align-items:center;" aria-label="Galdrar Mini">
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 916 140" height="32" style="display:block;width:auto;">
        <title>Galdrar Mini</title>
        <defs><linearGradient id="gBrass" gradientUnits="userSpaceOnUse" x1="0" y1="64" x2="0" y2="456"><stop offset="0" stop-color="#e6c27f"/><stop offset=".5" stop-color="#d4a359"/><stop offset="1" stop-color="#b07a35"/></linearGradient></defs>
        <g transform="translate(-3.4 8.7) scale(0.232)"><path fill="url(#gBrass)" d="M 50 288 C 128 352 222 303 294 342 C 319 355 331 342 349 314 C 414 210 550 188 580 64 C 615 135 560 202 487 241 C 535 226 571 202 592 167 C 584 341 408 325 312 456 C 241 384 121 462 68 366 C 102 380 136 377 170 364 C 100 371 45 348 50 288 Z"/></g>
        <path transform="translate(150 119)" fill="#f2f2f3" d="M40.42 1.25Q29.17 1.25 21.39 -5.14Q13.61 -11.53 9.58 -23.12Q5.56 -34.72 5.56 -50.56Q5.56 -65.83 10.28 -77.29Q15 -88.75 23.26 -95.07Q31.53 -101.39 42.22 -101.39Q47.64 -101.39 52.08 -100.35Q56.53 -99.31 59.86 -97.64Q61.67 -96.67 61.67 -94.72L62.08 -73.61Q62.08 -71.25 60.42 -71.25Q58.89 -71.25 58.47 -73.06L57.36 -77.22Q54.31 -88.75 50.42 -93.06Q46.53 -97.36 39.72 -97.36Q29.58 -97.36 22.99 -85.35Q16.39 -73.33 16.39 -50.56Q16.39 -27.08 23.12 -14.79Q29.86 -2.5 40.42 -2.5Q46.11 -2.5 49.03 -5Q51.94 -7.5 51.94 -14.31V-44.72Q51.94 -47.64 51.04 -48.75Q50.14 -49.86 47.22 -50.14L41.81 -50.69Q40 -50.83 40 -52.36Q40 -53.89 42.08 -53.89H67.5Q69.58 -53.89 69.58 -52.22Q69.58 -50.97 68.06 -50.69L65.97 -50.42Q62.92 -50 62.36 -48.75Q61.81 -47.5 61.81 -44.58V-6.94Q61.81 -5.42 60.97 -4.51Q60.14 -3.61 58.06 -2.5Q54.72 -0.83 50.42 0.21Q46.11 1.25 40.42 1.25ZM78.19 0Q76.11 0 76.11 -1.39Q76.11 -2.78 78.06 -3.19L80.14 -3.61Q82.92 -4.17 84.31 -6.32Q85.69 -8.47 86.67 -12.36L108.19 -99.17Q108.47 -100.56 109.1 -100.97Q109.72 -101.39 110.28 -101.39Q110.97 -101.39 111.6 -100.97Q112.22 -100.56 112.5 -99.17L134.44 -11.11Q135.42 -7.22 136.67 -5.69Q137.92 -4.17 140.56 -3.61L142.64 -3.19Q144.58 -2.78 144.58 -1.39Q144.58 0 142.5 0H118.75Q116.81 0 116.81 -1.53Q116.81 -3.06 119.17 -3.19L121.81 -3.47Q124.17 -3.75 124.79 -5Q125.42 -6.25 124.72 -9.31L119.44 -30.83Q118.61 -34.44 114.86 -34.44H100.28Q96.67 -34.44 95.69 -30.83L90.97 -12.22Q88.89 -4.31 95.14 -3.47L97.22 -3.19Q99.58 -2.78 99.58 -1.53Q99.58 0 97.64 0ZM99.86 -38.61H115.14Q117.36 -38.61 116.94 -40.97L108.06 -78.19H107.36L98.06 -40.97Q97.64 -38.61 99.86 -38.61ZM151.67 0Q149.58 0 149.58 -1.53Q149.58 -2.78 151.39 -3.19L154.58 -3.75Q157.5 -4.31 158.4 -5.28Q159.31 -6.25 159.31 -9.17V-90.83Q159.31 -93.75 158.4 -94.72Q157.5 -95.69 154.58 -96.25L151.39 -96.81Q149.58 -97.22 149.58 -98.47Q149.58 -100 151.67 -100H177.08Q179.17 -100 179.17 -98.33Q179.17 -97.08 177.64 -96.81L173.89 -96.25Q170.97 -95.83 170.07 -94.72Q169.17 -93.61 169.17 -90.69V-12.92Q169.17 -7.92 172.01 -5.69Q174.86 -3.47 179.17 -3.47Q182.36 -3.47 185.76 -4.79Q189.17 -6.11 191.94 -9.79Q194.72 -13.47 196.11 -20.56L197.92 -29.86Q198.33 -31.67 200 -31.67Q201.94 -31.67 201.67 -29.31L200 -3.19Q199.72 0 196.53 0ZM215.28 0Q213.19 0 213.19 -1.53Q213.19 -2.78 215 -3.19L218.19 -3.75Q222.92 -4.58 222.92 -9.17V-90.83Q222.92 -93.75 222.01 -94.72Q221.11 -95.69 218.19 -96.25L215 -96.81Q213.19 -97.22 213.19 -98.47Q213.19 -100 215.28 -100H243.33Q254.17 -100 262.08 -93.68Q270 -87.36 274.31 -75.97Q278.61 -64.58 278.61 -49.58Q278.61 -34.44 274.1 -23.33Q269.58 -12.22 261.39 -6.11Q253.19 0 241.94 0ZM242.5 -3.61Q254.86 -3.61 261.32 -15.42Q267.78 -27.22 267.78 -49.58Q267.78 -71.81 261.6 -84.1Q255.42 -96.39 243.33 -96.39Q232.78 -96.39 232.78 -86.25V-13.75Q232.78 -8.19 235.07 -5.9Q237.36 -3.61 242.5 -3.61ZM351.53 1.25Q339.44 1.25 336.11 -14.58L332.92 -30Q331.39 -37.5 329.51 -41.39Q327.64 -45.28 324.38 -46.67Q321.11 -48.06 315.42 -48.06Q313.47 -48.06 312.36 -47.01Q311.25 -45.97 311.25 -44.44V-9.72Q311.25 -6.81 312.36 -5.76Q313.47 -4.72 317.36 -4.03L322.5 -3.19Q324.03 -2.92 324.03 -1.67Q324.03 0 321.94 0H293.75Q291.67 0 291.67 -1.53Q291.67 -2.78 293.47 -3.19L296.67 -3.75Q299.58 -4.31 300.49 -5.28Q301.39 -6.25 301.39 -9.17V-90.83Q301.39 -93.75 300.49 -94.72Q299.58 -95.69 296.67 -96.25L293.47 -96.81Q291.67 -97.22 291.67 -98.47Q291.67 -100 293.75 -100H321.94Q330.14 -100 336.53 -96.81Q342.92 -93.61 346.53 -87.99Q350.14 -82.36 350.14 -75Q350.14 -66.25 344.86 -59.24Q339.58 -52.22 331.53 -49.31Q330.56 -49.03 330.49 -48.4Q330.42 -47.78 331.39 -47.36Q335.83 -45.28 338.4 -41.53Q340.97 -37.78 342.36 -31.53L345.42 -17.36Q346.94 -10.14 349.03 -7.08Q351.11 -4.03 354.31 -4.03Q355.42 -4.03 356.32 -4.38Q357.22 -4.72 358.61 -5.69Q359.72 -6.39 360.69 -6.04Q361.67 -5.69 361.67 -4.58Q361.67 -2.22 358.61 -0.49Q355.56 1.25 351.53 1.25ZM320.56 -51.53Q330 -51.53 334.86 -57.85Q339.72 -64.17 339.72 -74.72Q339.72 -85 334.1 -90.76Q328.47 -96.53 318.61 -96.53Q311.25 -96.53 311.25 -90.97V-59.17Q311.25 -51.53 320.56 -51.53ZM359.17 0Q357.08 0 357.08 -1.39Q357.08 -2.78 359.03 -3.19L361.11 -3.61Q363.89 -4.17 365.28 -6.32Q366.67 -8.47 367.64 -12.36L389.17 -99.17Q389.44 -100.56 390.07 -100.97Q390.69 -101.39 391.25 -101.39Q391.94 -101.39 392.57 -100.97Q393.19 -100.56 393.47 -99.17L415.42 -11.11Q416.39 -7.22 417.64 -5.69Q418.89 -4.17 421.53 -3.61L423.61 -3.19Q425.56 -2.78 425.56 -1.39Q425.56 0 423.47 0H399.72Q397.78 0 397.78 -1.53Q397.78 -3.06 400.14 -3.19L402.78 -3.47Q405.14 -3.75 405.76 -5Q406.39 -6.25 405.69 -9.31L400.42 -30.83Q399.58 -34.44 395.83 -34.44H381.25Q377.64 -34.44 376.67 -30.83L371.94 -12.22Q369.86 -4.31 376.11 -3.47L378.19 -3.19Q380.56 -2.78 380.56 -1.53Q380.56 0 378.61 0ZM380.83 -38.61H396.11Q398.33 -38.61 397.92 -40.97L389.03 -78.19H388.33L379.03 -40.97Q378.61 -38.61 380.83 -38.61ZM490.42 1.25Q478.33 1.25 475 -14.58L471.81 -30Q470.28 -37.5 468.4 -41.39Q466.53 -45.28 463.26 -46.67Q460 -48.06 454.31 -48.06Q452.36 -48.06 451.25 -47.01Q450.14 -45.97 450.14 -44.44V-9.72Q450.14 -6.81 451.25 -5.76Q452.36 -4.72 456.25 -4.03L461.39 -3.19Q462.92 -2.92 462.92 -1.67Q462.92 0 460.83 0H432.64Q430.56 0 430.56 -1.53Q430.56 -2.78 432.36 -3.19L435.56 -3.75Q438.47 -4.31 439.38 -5.28Q440.28 -6.25 440.28 -9.17V-90.83Q440.28 -93.75 439.38 -94.72Q438.47 -95.69 435.56 -96.25L432.36 -96.81Q430.56 -97.22 430.56 -98.47Q430.56 -100 432.64 -100H460.83Q469.03 -100 475.42 -96.81Q481.81 -93.61 485.42 -87.99Q489.03 -82.36 489.03 -75Q489.03 -66.25 483.75 -59.24Q478.47 -52.22 470.42 -49.31Q469.44 -49.03 469.38 -48.4Q469.31 -47.78 470.28 -47.36Q474.72 -45.28 477.29 -41.53Q479.86 -37.78 481.25 -31.53L484.31 -17.36Q485.83 -10.14 487.92 -7.08Q490 -4.03 493.19 -4.03Q494.31 -4.03 495.21 -4.38Q496.11 -4.72 497.5 -5.69Q498.61 -6.39 499.58 -6.04Q500.56 -5.69 500.56 -4.58Q500.56 -2.22 497.5 -0.49Q494.44 1.25 490.42 1.25ZM459.44 -51.53Q468.89 -51.53 473.75 -57.85Q478.61 -64.17 478.61 -74.72Q478.61 -85 472.99 -90.76Q467.36 -96.53 457.5 -96.53Q450.14 -96.53 450.14 -90.97V-59.17Q450.14 -51.53 459.44 -51.53Z"/>
        <path transform="translate(678 119) scale(1.75)" fill="#e2b874" d="M3.63 0V-30H9.89L18.8 -5.37L27.72 -30H33.97V0H29.41V-21.97L21.34 -0.04H16.27L8.2 -21.97V0ZM54.85 0V-30H59.41V0ZM80.28 0V-30H86.07L99.93 -5.54V-30H104.49V0H98.49L84.85 -23.92V0ZM125.37 0V-30H129.93V0Z"/>
      </svg>
    </span>
    <div class="tabs">
      <button class="tab-btn active" data-tab="create">Create (Image &amp; Video)</button>
      <button class="tab-btn" data-tab="grade">Grade &amp; Grain</button>
    </div>
    <div class="spacer"></div>
    <a class="site-promo" href="https://galdrar.is" target="_blank" rel="noopener noreferrer" title="Galdrar Studio — 3D Stage, 2D Canvas, Video &amp; Persistent Characters">Galdrar Studio · <strong>galdrar.is ↗</strong></a>
    <span class="vram-pill" id="vramPill">VRAM: ...</span>
    <button class="mini-btn" id="freeComfyBtn" style="display:none;" title="Ask local ComfyUI to unload models">Free ComfyUI VRAM</button>
  </header>

  <main>
    <section id="createView" class="view active">
      <div class="create-left">
        <div class="llm-bar" id="llmBar">
          <div class="card-title">
            <span>✦ Local Vision Director (Ollama)</span>
            <span class="hint" id="llmStatusHint">Detecting...</span>
          </div>
          <div class="llm-row">
            <select id="llmModelSelect" aria-label="Ollama director model"></select>
            <button type="button" class="mini-btn" id="llmRefreshBtn" title="Refresh Ollama models">↻</button>
          </div>
          <div class="llm-meta">
            <label title="Send keep_alive: 0 right after writing so 100% VRAM is free for Tela">
              <input type="checkbox" id="llmUnloadAfter" checked /> Auto-free VRAM after writing
            </label>
            <span id="llmVisionBadge"></span>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>1 · Character Sheet (16:9 3-View)</span>
            <span class="hint">5120×2880 · H3-Image</span>
          </div>
          <div class="field">
            <div class="field-head">
              <label for="sheetPrompt">Describe your character (auto-formatted as 16:9 3-view sheet)</label>
              <div class="pill-row llm-only" style="display:none;">
                <button type="button" class="mini-btn" id="undoSheetBtn" style="display:none;">Undo</button>
                <button type="button" class="direct-btn" id="directSheetBtn" title="Expand rough idea into a 3-view H3-Image character sheet prompt">✦ Direct</button>
              </div>
            </div>
            <textarea id="sheetPrompt" rows="3" placeholder="Rugged 38-year-old Icelandic Viking in a dark wolf-fur cloak and worn wool tunic..."></textarea>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="sheetName">Sheet Name</label>
              <input id="sheetName" type="text" value="char_sheet" />
            </div>
            <div class="field">
              <label for="sheetSeed">Seed (-1 random)</label>
              <input id="sheetSeed" type="number" value="-1" />
            </div>
          </div>
          <div class="row-btns">
            <button id="genSheetBtn" class="primary">Generate Character Sheet</button>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>2 · First &amp; Last Frames from Sheet</span>
            <span class="hint">Auto-wires to Step 3</span>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="activeSheetSelect">Character Sheet (&lt;Picture 1&gt;)</label>
              <select id="activeSheetSelect"></select>
            </div>
            <div class="field">
              <label for="frameSize">Frame Resolution</label>
              <select id="frameSize">
                <option value="2560x1440" selected>2560×1440 (2.5K 16:9 Fast)</option>
                <option value="3840x2176">3840×2176 (4K 16:9)</option>
                <option value="5120x2880">5120×2880 (14.7 MP 16:9)</option>
              </select>
            </div>
          </div>

          <div class="field">
            <div class="field-head">
              <label for="f1Prompt">First Frame Scene (auto-locks identity to Sheet)</label>
              <div class="pill-row llm-only" style="display:none;">
                <button type="button" class="mini-btn" id="undoF1Btn" style="display:none;">Undo</button>
                <button type="button" class="direct-btn" id="directF1Btn" title="Read Character Sheet via vision and write a grounded First Frame cinema prompt">✦ Direct</button>
              </div>
            </div>
            <textarea id="f1Prompt" rows="2" placeholder="Medium-wide shot on a rainy downtown Tokyo crosswalk, overcast daylight..."></textarea>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="f1Name">First Frame Name</label>
              <input id="f1Name" type="text" value="scene_first" />
            </div>
            <div class="field">
              <label for="f1Seed">Seed (-1 random)</label>
              <input id="f1Seed" type="number" value="-1" />
            </div>
          </div>
          <div class="row-btns">
            <button id="genF1Btn" class="primary">Generate First Frame</button>
          </div>

          <hr style="border:0;border-top:1px solid var(--border);margin:2px 0;" />

          <div class="field">
            <div class="field-head">
              <label for="f2Prompt">Optional Last Frame (locks identity + room/light)</label>
              <div class="pill-row llm-only" style="display:none;">
                <button type="button" class="mini-btn" id="undoF2Btn" style="display:none;">Undo</button>
                <button type="button" class="direct-btn" id="directF2Btn" title="Read Character Sheet + First Frame via vision and write a continuous closing beat">✦ Direct</button>
              </div>
            </div>
            <textarea id="f2Prompt" rows="2" placeholder="Leave blank for First-Frame-only video, or describe the closing beat..."></textarea>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="f2Name">Last Frame Name</label>
              <input id="f2Name" type="text" value="scene_last" />
            </div>
            <div class="field">
              <label for="f2Seed">Seed (-1 random)</label>
              <input id="f2Seed" type="number" value="-1" />
            </div>
          </div>
          <div class="row-btns">
            <button id="genF2Btn">Generate Last Frame</button>
            <button id="clearLastBtn" type="button">Use First Frame Only</button>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>3 · H3 Video + Audio (Tela)</span>
            <span class="hint">CUDA Graph + Spark + INT4 Text</span>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="vidMode">Video Mode</label>
              <select id="vidMode">
                <option value="fl2va" selected>Keyframes (FL2VA · First / Last)</option>
                <option value="ref2va">Reference-Locked (Ref2VA · Sheet + Refs)</option>
              </select>
            </div>
            <div class="field">
              <label for="vidCkpt">H3 Video Checkpoint</label>
              <select id="vidCkpt"></select>
            </div>
          </div>
          <div class="hint" id="vidModeHint" style="margin:-4px 0 8px;"></div>
          <div class="grid2">
            <div class="field">
              <label for="vidSpeed">Speed Mode</label>
              <select id="vidSpeed">
                <option value="turbo8">Turbo 8-Step (FL2VA · ~3× faster)</option>
                <option value="pika6" hidden>Turbo 6-Step (Pika Ref2VA)</option>
                <option value="quality25" selected>Quality 25-Step (Base)</option>
              </select>
            </div>
            <div class="field">
              <label for="vidAudio">Audio</label>
              <select id="vidAudio">
                <option value="generate" selected>Generate</option>
                <option value="none">Silent</option>
              </select>
            </div>
          </div>
          <div class="grid2" id="fl2vaFields">
            <div class="field">
              <label for="firstFrameSelect">First Frame</label>
              <select id="firstFrameSelect"></select>
            </div>
            <div class="field">
              <label for="lastFrameSelect">Last Frame (Optional)</label>
              <select id="lastFrameSelect"></select>
            </div>
          </div>
          <div id="ref2vaFields" style="display:none;">
            <div class="grid2">
              <div class="field">
                <label for="vidRef1Select">Ref 1 · Sheet (&lt;Picture 1&gt;)</label>
                <select id="vidRef1Select"></select>
              </div>
              <div class="field">
                <label for="vidRef2Select">Ref 2 · Scene / Start (&lt;Picture 2&gt;)</label>
                <select id="vidRef2Select"></select>
              </div>
            </div>
            <div class="grid2">
              <div class="field">
                <label for="vidRef3Select">Ref 3 · Extra / End (&lt;Picture 3&gt;, Opt.)</label>
                <select id="vidRef3Select"></select>
              </div>
              <div class="field">
                <label for="vidRefSize">Ref Detail (Sheet / Face Sharpness)</label>
                <select id="vidRefSize">
                  <option value="1920x1088" selected>1080p (2.09 MP · Max Face Detail)</option>
                  <option value="1.5mp">1.5 MP (Balanced Sharp)</option>
                  <option value="0.92mp">0.92 MP (Fast / Low VRAM)</option>
                </select>
              </div>
            </div>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="vidSize">Resolution</label>
              <select id="vidSize">
                <option value="1280x704" selected>1280×704 (Fast)</option>
                <option value="1312x736">1312×736 (0.97 MP)</option>
                <option value="1600x896">1600×896 (HD 1.4 MP)</option>
                <option value="1920x1088">1920×1088 (1080p)</option>
              </select>
            </div>
            <div class="field">
              <label for="vidFrames">Duration</label>
              <select id="vidFrames">
                <option value="73">3.0 s (73 f)</option>
                <option value="124" selected>5.2 s (124 f)</option>
                <option value="175">7.3 s (175 f)</option>
                <option value="243">10.1 s (243 f)</option>
              </select>
            </div>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="vidLora">Extra LoRA (Optional)</label>
              <select id="vidLora"></select>
            </div>
            <div class="field">
              <label for="vidLoraStr">LoRA Strength</label>
              <input id="vidLoraStr" type="number" step="0.1" min="0.1" max="1.5" value="0.6" />
            </div>
          </div>
          <div class="field">
            <div class="field-head">
              <label for="vidPrompt">Video Prompt</label>
              <div class="pill-row">
                <button type="button" class="mini-btn" id="addMatteBtn">+ Soft Matte</button>
                <button type="button" class="mini-btn" id="addSpeechBtn">+ Speech</button>
                <button type="button" class="mini-btn llm-only" id="undoVidBtn" style="display:none;">Undo</button>
                <button type="button" class="direct-btn llm-only" id="directVidBtn" style="display:none;" title="Inspect First + Last Frames via vision and compile a native MiniMax H3 video+audio prompt">✦ Direct H3</button>
              </div>
            </div>
            <textarea id="vidPrompt" rows="4" placeholder="Slow cinematic push-in... Speaking calmly: <d>[English] Hello!</d>"></textarea>
          </div>
          <div class="grid2">
            <div class="field">
              <label for="vidName">Video Name</label>
              <input id="vidName" type="text" value="galdrar_clip" />
            </div>
            <div class="field">
              <label for="vidSeed">Seed (-1 random)</label>
              <input id="vidSeed" type="number" value="-1" />
            </div>
          </div>
          <div class="row-btns">
            <button id="genVidBtn" class="primary">Generate Video</button>
            <button id="cancelJobBtn" class="danger" disabled>Cancel</button>
          </div>
        </div>
      </div>

      <div class="create-right">
        <div class="preview-actions">
          <strong id="activeAssetLabel">Select a still or render something</strong>
          <div class="spacer"></div>
          <button class="mini-btn" id="useSheetBtn" disabled>Use as Sheet</button>
          <button class="mini-btn" id="useFirstBtn" disabled>Set First Frame</button>
          <button class="mini-btn" id="useLastBtn" disabled>Set Last Frame</button>
          <button class="mini-btn primary" id="sendGradeBtn" disabled>Open in Grade &amp; Grain →</button>
        </div>

        <div class="preview-box" id="createPreviewBox">
          <span class="hint">Generated stills and videos appear here</span>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <span class="hint" id="jobStatusLine">Idle</span>
            <button class="mini-btn" id="refreshAssetsBtn">Refresh Gallery</button>
          </div>
          <div class="log-box" id="logBox">Ready.</div>
        </div>

        <div>
          <h3 style="margin-bottom:6px;">Stills in outputs (click to preview or assign)</h3>
          <div class="gallery-strip" id="imageGallery"></div>
        </div>
      </div>
    </section>

    <section id="gradeView" class="view">
      <div class="stage">
        <div class="topbar">
          <select id="clipSelect" style="min-width:260px;"></select>
          <button id="refreshBtn" title="Reload list and select the newest video">Refresh (Newest)</button>
          <label class="hint" style="display:flex;align-items:center;gap:5px;cursor:pointer;">
            <input type="checkbox" id="wipeToggle" checked /> Split Before/After
          </label>
          <button id="trueFrameBtn">True FFmpeg Frame</button>
        </div>

        <div class="viewport" id="viewport">
          <canvas id="gl"></canvas>
          <img id="trueFrame" alt="True FFmpeg frame preview" />
          <div class="wipe-line" id="wipeLine"></div>
          <div class="badge" id="leftBadge">ORIGINAL</div>
          <div class="badge right" id="rightBadge">GRADED (LIVE)</div>
        </div>

        <div class="transport">
          <button id="playBtn">Pause</button>
          <input type="range" id="scrub" min="0" max="1" step="0.001" value="0" />
          <span class="time" id="timeLabel">0.00 / 0.00s</span>
          <button id="muteBtn">Mute</button>
        </div>
      </div>

      <div class="sidebar">
        <div>
          <h3>Quick Presets</h3>
          <div class="presets" id="presetGrid"></div>
        </div>

        <div>
          <h3>Primary Grade</h3>
          <div class="slider-row">
            <label for="contrast">Contrast</label><span class="val" id="contrastVal"></span>
            <input id="contrast" type="range" min="0.50" max="1.40" step="0.01" />
          </div>
          <div class="slider-row">
            <label for="brightness">Lift / Brightness</label><span class="val" id="brightnessVal"></span>
            <input id="brightness" type="range" min="-0.15" max="0.15" step="0.005" />
          </div>
          <div class="slider-row">
            <label for="saturation">Saturation</label><span class="val" id="saturationVal"></span>
            <input id="saturation" type="range" min="0.00" max="1.50" step="0.01" />
          </div>
          <div class="slider-row">
            <label for="gamma">Midtone Gamma</label><span class="val" id="gammaVal"></span>
            <input id="gamma" type="range" min="0.75" max="1.35" step="0.01" />
          </div>
        </div>

        <div>
          <h3>Color Balance (Cool ↔ Warm)</h3>
          <div class="slider-row">
            <label for="shadowTemp">Shadows Cool ↔ Warm</label><span class="val" id="shadowTempVal"></span>
            <input id="shadowTemp" type="range" min="-0.15" max="0.15" step="0.005" />
          </div>
          <div class="slider-row">
            <label for="midTemp">Midtones Cool ↔ Warm</label><span class="val" id="midTempVal"></span>
            <input id="midTemp" type="range" min="-0.15" max="0.15" step="0.005" />
          </div>
        </div>

        <div>
          <h3>Film Texture &amp; Lens</h3>
          <div class="slider-row">
            <label for="grain">35mm Film Grain</label><span class="val" id="grainVal"></span>
            <input id="grain" type="range" min="0" max="12" step="1" />
          </div>
          <div class="slider-row">
            <label for="vignette">Soft Vignette</label><span class="val" id="vignetteVal"></span>
            <input id="vignette" type="range" min="0" max="1" step="0.02" />
          </div>
        </div>

        <div>
          <h3>FFmpeg Filter String</h3>
          <div class="cmd-box" id="vfBox"></div>
          <div class="row-btns" style="margin-top:8px;">
            <button id="copyBtn">Copy Filter</button>
            <button id="exportBtn" class="primary">Export Graded MP4</button>
          </div>
          <div class="status" id="status"></div>
          <div class="hint" style="margin-top:4px;">Drag across the video to move the wipe. Hold <b>Space</b> for original.</div>
        </div>
      </div>
    </section>
  </main>

  <video id="vid" crossorigin="anonymous" loop playsinline style="display:none;"></video>

<script>
const tabBtns = document.querySelectorAll(".tab-btn");
const createView = document.getElementById("createView");
const gradeView = document.getElementById("gradeView");
const freeComfyBtn = document.getElementById("freeComfyBtn");
const vramPill = document.getElementById("vramPill");

let latestCreatedVideo = null;
let loadedClipName = null;

function switchTab(tab, selectClip = null) {
  tabBtns.forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
  createView.classList.toggle("active", tab === "create");
  gradeView.classList.toggle("active", tab === "grade");
  if (tab === "grade") {
    const target = selectClip || latestCreatedVideo;
    latestCreatedVideo = null;
    loadClips(target, Boolean(target));
  } else {
    vid.pause();
  }
}
tabBtns.forEach(b => b.onclick = () => switchTab(b.dataset.tab));

async function refreshVram() {
  try {
    const r = await fetch("/api/vram", { cache: "no-store" });
    const d = await r.json();
    freeComfyBtn.style.display = d.comfyui ? "inline-block" : "none";
    if (d.free_mb != null) {
      const freeGb = (d.free_mb / 1024).toFixed(1);
      const totGb = (d.total_mb / 1024).toFixed(1);
      vramPill.textContent = `VRAM: ${freeGb} / ${totGb} GB free`;
      vramPill.classList.toggle("low", d.free_mb < 12000);
    } else if (!d.tela_ok) {
      vramPill.textContent = "tela not found on PATH";
      vramPill.classList.add("low");
    }
  } catch {}
}
freeComfyBtn.onclick = async () => {
  const r = await fetch("/api/free-comfyui", { method: "POST" });
  const d = await r.json();
  document.getElementById("jobStatusLine").textContent = d.ok ? "ComfyUI VRAM freed." : ("ComfyUI free: " + d.error);
  setTimeout(refreshVram, 600);
};
refreshVram();
setInterval(refreshVram, 5000);

// ======================== CREATE TAB ========================
const sheetPrompt = document.getElementById("sheetPrompt");
const sheetName = document.getElementById("sheetName");
const sheetSeed = document.getElementById("sheetSeed");
const activeSheetSelect = document.getElementById("activeSheetSelect");
const frameSize = document.getElementById("frameSize");
const f1Prompt = document.getElementById("f1Prompt");
const f1Name = document.getElementById("f1Name");
const f1Seed = document.getElementById("f1Seed");
const f2Prompt = document.getElementById("f2Prompt");
const f2Name = document.getElementById("f2Name");
const f2Seed = document.getElementById("f2Seed");
const firstFrameSelect = document.getElementById("firstFrameSelect");
const lastFrameSelect = document.getElementById("lastFrameSelect");
const vidMode = document.getElementById("vidMode");
const vidModeHint = document.getElementById("vidModeHint");
const fl2vaFields = document.getElementById("fl2vaFields");
const ref2vaFields = document.getElementById("ref2vaFields");
const vidRef1Select = document.getElementById("vidRef1Select");
const vidRef2Select = document.getElementById("vidRef2Select");
const vidRef3Select = document.getElementById("vidRef3Select");
const vidRefSize = document.getElementById("vidRefSize");
const vidCkpt = document.getElementById("vidCkpt");
const vidSpeed = document.getElementById("vidSpeed");
let installedCheckpoints = [];
let hasFl2vaTurboLora = false;
let hasPikaRef2vaLora = false;
const vidSize = document.getElementById("vidSize");
const vidFrames = document.getElementById("vidFrames");
const vidAudio = document.getElementById("vidAudio");
const vidLora = document.getElementById("vidLora");
const vidLoraStr = document.getElementById("vidLoraStr");
const vidPrompt = document.getElementById("vidPrompt");
const vidName = document.getElementById("vidName");
const vidSeed = document.getElementById("vidSeed");
const genSheetBtn = document.getElementById("genSheetBtn");
const genF1Btn = document.getElementById("genF1Btn");
const genF2Btn = document.getElementById("genF2Btn");
const clearLastBtn = document.getElementById("clearLastBtn");
const genVidBtn = document.getElementById("genVidBtn");
const cancelJobBtn = document.getElementById("cancelJobBtn");
const logBox = document.getElementById("logBox");
const jobStatusLine = document.getElementById("jobStatusLine");
const imageGallery = document.getElementById("imageGallery");
const createPreviewBox = document.getElementById("createPreviewBox");
const activeAssetLabel = document.getElementById("activeAssetLabel");
const useSheetBtn = document.getElementById("useSheetBtn");
const useFirstBtn = document.getElementById("useFirstBtn");
const useLastBtn = document.getElementById("useLastBtn");
const sendGradeBtn = document.getElementById("sendGradeBtn");

let activeAsset = null;
let lastJobRunning = false;

// ======================== LOCAL OLLAMA VISION DIRECTOR ========================
const llmBar = document.getElementById("llmBar");
const llmModelSelect = document.getElementById("llmModelSelect");
const llmRefreshBtn = document.getElementById("llmRefreshBtn");
const llmUnloadAfter = document.getElementById("llmUnloadAfter");
const llmStatusHint = document.getElementById("llmStatusHint");
const llmVisionBadge = document.getElementById("llmVisionBadge");
let llmModels = [];
let llmBusy = false;

function updateLlmVisionBadge() {
  const m = llmModels.find(x => x.name === llmModelSelect.value);
  if (!m) { llmVisionBadge.textContent = ""; return; }
  llmVisionBadge.textContent = m.vision ? "Vision-grounded · reads keyframes" : "Text-only model";
  llmVisionBadge.style.color = m.vision ? "var(--ok)" : "var(--muted)";
}

async function loadLlmStatus(force = false) {
  try {
    const r = await fetch("/api/llm/status" + (force ? "?refresh=1" : ""), { cache: "no-store" });
    const d = await r.json();
    llmModels = d.models || [];
    const show = Boolean(d.available && llmModels.length > 0);
    llmBar.classList.toggle("visible", show);
    document.querySelectorAll(".llm-only").forEach(el => {
      if (el.id && el.id.startsWith("undo")) return;
      el.style.display = show ? (el.classList.contains("pill-row") ? "flex" : "inline-block") : "none";
    });
    if (!show) return;
    const prev = llmModelSelect.value;
    llmModelSelect.innerHTML = "";
    llmModels.forEach(m => {
      const o = document.createElement("option");
      o.value = m.name;
      const shortName = m.name.replace(/^hf\.co\/[^/]+\//, "");
      o.textContent = `${shortName} (${m.size_gb}GB${m.vision ? " · Vision" : ""})`;
      llmModelSelect.appendChild(o);
    });
    if (prev && llmModels.some(m => m.name === prev)) {
      llmModelSelect.value = prev;
    } else if (d.default_model) {
      llmModelSelect.value = d.default_model;
    }
    llmStatusHint.textContent = `${llmModels.length} local model${llmModels.length === 1 ? "" : "s"}`;
    updateLlmVisionBadge();
  } catch {}
}

llmModelSelect.addEventListener("change", updateLlmVisionBadge);
llmRefreshBtn.onclick = () => loadLlmStatus(true);

const DIRECT_TARGETS = {
  sheet: {
    area: sheetPrompt,
    btn: document.getElementById("directSheetBtn"),
    undoBtn: document.getElementById("undoSheetBtn"),
    label: "✦ Direct",
    getRefs: () => ({ ref1: null, ref2: null }),
  },
  first_frame: {
    area: f1Prompt,
    btn: document.getElementById("directF1Btn"),
    undoBtn: document.getElementById("undoF1Btn"),
    label: "✦ Direct",
    getRefs: () => ({ ref1: activeSheetSelect.value || null, ref2: null }),
  },
  last_frame: {
    area: f2Prompt,
    btn: document.getElementById("directF2Btn"),
    undoBtn: document.getElementById("undoF2Btn"),
    label: "✦ Direct",
    getRefs: () => ({ ref1: activeSheetSelect.value || null, ref2: firstFrameSelect.value || null }),
  },
  video: {
    area: vidPrompt,
    btn: document.getElementById("directVidBtn"),
    undoBtn: document.getElementById("undoVidBtn"),
    label: "✦ Direct H3",
    getRefs: () => vidMode.value === "ref2va"
      ? { ref1: vidRef1Select.value || null, ref2: vidRef2Select.value || null, ref3: vidRef3Select.value || null, video_mode: "ref2va" }
      : { ref1: firstFrameSelect.value || null, ref2: lastFrameSelect.value || null, ref3: null, video_mode: "fl2va" },
  },
};

function setDirectButtonsDisabled(disabled) {
  Object.values(DIRECT_TARGETS).forEach(t => { if (t.btn) t.btn.disabled = disabled; });
}

async function runDirect(mode) {
  if (llmBusy) return;
  const target = DIRECT_TARGETS[mode];
  const refs = target.getRefs();
  const idea = target.area.value.trim();
  if (!idea && !(mode === "video" && refs.video_mode !== "ref2va" && refs.ref1 && refs.ref2)) {
    llmStatusHint.textContent = "Type a short idea first.";
    target.area.focus();
    return;
  }
  llmBusy = true;
  setDirectButtonsDisabled(true);
  target.btn.textContent = "Directing…";
  llmStatusHint.textContent = "Writing with " + llmModelSelect.value.replace(/^hf\.co\/[^/]+\//, "") + "…";
  try {
    const r = await fetch("/api/llm/direct", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode,
        video_mode: refs.video_mode || "fl2va",
        model: llmModelSelect.value,
        idea,
        ref1: refs.ref1,
        ref2: refs.ref2,
        ref3: refs.ref3 || null,
        frames: parseInt(vidFrames.value, 10) || 124,
        audio: vidAudio.value || "generate",
        unload_after: llmUnloadAfter.checked,
      }),
    });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      llmStatusHint.textContent = "LLM error: " + (d.error || r.statusText);
      return;
    }
    target.area.dataset.prevPrompt = target.area.value;
    target.area.value = d.prompt;
    if (mode === "video" && target.area.rows < 7) target.area.rows = 7;
    if (mode !== "video" && target.area.rows < 4) target.area.rows = 4;
    if (target.undoBtn) target.undoBtn.style.display = "inline-block";
    const visNote = d.used_vision ? ` · saw ${d.vision_images} img` : "";
    const freeNote = d.unloaded ? " · VRAM freed" : "";
    llmStatusHint.textContent = `Done in ${d.seconds}s${visNote}${freeNote}`;
    setTimeout(refreshVram, 500);
  } catch (err) {
    llmStatusHint.textContent = "LLM error: " + err.message;
  } finally {
    llmBusy = false;
    setDirectButtonsDisabled(false);
    target.btn.textContent = target.label;
  }
}

Object.entries(DIRECT_TARGETS).forEach(([mode, t]) => {
  if (t.btn) t.btn.onclick = () => runDirect(mode);
  if (t.undoBtn) {
    t.undoBtn.onclick = () => {
      if (t.area.dataset.prevPrompt !== undefined) {
        t.area.value = t.area.dataset.prevPrompt;
        delete t.area.dataset.prevPrompt;
      }
      t.undoBtn.style.display = "none";
    };
  }
});
loadLlmStatus();

document.getElementById("addMatteBtn").onclick = () => {
  const s = " Soft diffused overcast daylight, matte low-contrast natural exposure, gentle lifted shadows.";
  if (!vidPrompt.value.includes("matte low-contrast")) vidPrompt.value = (vidPrompt.value.trim() + s).trim();
};
document.getElementById("addSpeechBtn").onclick = () => {
  const s = ' Speaking in a clear, calm, natural voice: <d>[English] Welcome to bare metal render.</d>';
  vidPrompt.value = (vidPrompt.value.trim() + s).trim();
};
clearLastBtn.onclick = () => {
  lastFrameSelect.value = "";
  jobStatusLine.textContent = "Last Frame cleared — Video will use First Frame only.";
};
vidSpeed.addEventListener("change", () => { vidSpeed.dataset.userSet = "1"; });

function isRef2vaCkpt(name) {
  return (name || "").toLowerCase().includes("ref2va");
}

function pickPreferredCkpt(mode) {
  if (mode === "ref2va") {
    return installedCheckpoints.find(c => c === "minimax-h3-ref2va-int4.safetensors")
      || installedCheckpoints.find(c => isRef2vaCkpt(c))
      || "";
  }
  return installedCheckpoints.find(c => c === "minimax-h3-fl2va-int4.safetensors")
    || installedCheckpoints.find(c => c === "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    || installedCheckpoints.find(c => !isRef2vaCkpt(c))
    || installedCheckpoints[0] || "";
}

function applyVideoModeUI({ autoPickCkpt = false } = {}) {
  const isRef = vidMode.value === "ref2va";
  fl2vaFields.style.display = isRef ? "none" : "grid";
  ref2vaFields.style.display = isRef ? "block" : "none";

  const optTurbo8 = vidSpeed.querySelector('option[value="turbo8"]');
  const optPika6 = vidSpeed.querySelector('option[value="pika6"]');
  if (optTurbo8) {
    optTurbo8.hidden = isRef;
    optTurbo8.disabled = isRef || !hasFl2vaTurboLora;
  }
  if (optPika6) {
    optPika6.hidden = !isRef;
    optPika6.disabled = !isRef || !hasPikaRef2vaLora;
    optPika6.textContent = hasPikaRef2vaLora
      ? "Turbo 6-Step (Pika Ref2VA)"
      : "Turbo 6-Step (install pika_h3_flex_ref2va LoRA)";
  }

  if (isRef) {
    if (vidSpeed.value === "turbo8" || (vidSpeed.value === "pika6" && !hasPikaRef2vaLora)) {
      vidSpeed.value = hasPikaRef2vaLora ? "pika6" : "quality25";
    }
    if (!vidRef1Select.value && activeSheetSelect.value) vidRef1Select.value = activeSheetSelect.value;
    if (!vidRef2Select.value && firstFrameSelect.value) vidRef2Select.value = firstFrameSelect.value;
  } else {
    if (vidSpeed.value === "pika6") {
      vidSpeed.value = hasFl2vaTurboLora ? "turbo8" : "quality25";
    }
  }

  if (autoPickCkpt) {
    const cur = vidCkpt.value;
    if (isRef && !isRef2vaCkpt(cur)) {
      const pref = pickPreferredCkpt("ref2va");
      if (pref) vidCkpt.value = pref;
    } else if (!isRef && isRef2vaCkpt(cur)) {
      const pref = pickPreferredCkpt("fl2va");
      if (pref) vidCkpt.value = pref;
    }
  }

  if (isRef) {
    const hasRefCkpt = isRef2vaCkpt(vidCkpt.value);
    vidModeHint.textContent = hasRefCkpt
      ? "Passes --ref images (<Picture 1..3>) to Ref2VA. Use ✦ Direct H3 for the 6-section Ref2VA format."
      : "No *ref2va* checkpoint selected — pick a Ref2VA checkpoint (e.g. minimax_h3_ref2va_*) for --ref conditioning.";
    vidModeHint.style.color = hasRefCkpt ? "var(--muted)" : "var(--warn)";
    const btn = document.getElementById("directVidBtn");
    if (btn) btn.title = "Inspect Ref 1–3 via vision and compile an official 6-section MiniMax H3 Ref2VA prompt";
  } else {
    vidModeHint.textContent = "Passes --first-frame / --last-frame to FL2VA (mutually exclusive with --ref in tela).";
    vidModeHint.style.color = "var(--muted)";
    const btn = document.getElementById("directVidBtn");
    if (btn) btn.title = "Inspect First + Last Frames via vision and compile a native MiniMax H3 FL2VA prompt";
  }
}

vidMode.addEventListener("change", () => applyVideoModeUI({ autoPickCkpt: true }));
vidCkpt.addEventListener("change", () => {
  const ckptIsRef = isRef2vaCkpt(vidCkpt.value);
  if (ckptIsRef && vidMode.value !== "ref2va") {
    vidMode.value = "ref2va";
  } else if (!ckptIsRef && vidMode.value === "ref2va") {
    vidMode.value = "fl2va";
  }
  applyVideoModeUI({ autoPickCkpt: false });
});
activeSheetSelect.addEventListener("change", () => {
  if (activeSheetSelect.value) vidRef1Select.value = activeSheetSelect.value;
});
firstFrameSelect.addEventListener("change", () => {
  if (firstFrameSelect.value) vidRef2Select.value = firstFrameSelect.value;
});

function populateSelect(sel, items, emptyLabel, preferred = null) {
  const prev = preferred !== null ? preferred : sel.value;
  sel.innerHTML = "";
  const opt0 = document.createElement("option");
  opt0.value = "";
  opt0.textContent = emptyLabel;
  sel.appendChild(opt0);
  items.forEach(name => {
    const o = document.createElement("option");
    o.value = name;
    o.textContent = name;
    sel.appendChild(o);
  });
  if (prev && items.includes(prev)) sel.value = prev;
}

function showAssetPreview(name, type) {
  activeAsset = { name, type };
  activeAssetLabel.textContent = name;
  createPreviewBox.innerHTML = "";
  const isImg = type === "image";
  useSheetBtn.disabled = !isImg;
  useFirstBtn.disabled = !isImg;
  useLastBtn.disabled = !isImg;
  sendGradeBtn.disabled = isImg;

  if (isImg) {
    const img = document.createElement("img");
    img.src = "/image/" + encodeURIComponent(name) + "?t=" + Date.now();
    createPreviewBox.appendChild(img);
  } else {
    const v = document.createElement("video");
    v.src = "/video/" + encodeURIComponent(name) + "?t=" + Date.now();
    v.controls = true;
    v.autoplay = true;
    v.loop = true;
    createPreviewBox.appendChild(v);
  }
  document.querySelectorAll(".thumb").forEach(el => {
    el.classList.toggle("selected", el.dataset.name === name);
  });
}

useSheetBtn.onclick = () => {
  if (activeAsset?.type === "image") {
    activeSheetSelect.value = activeAsset.name;
    vidRef1Select.value = activeAsset.name;
  }
};
useFirstBtn.onclick = () => {
  if (activeAsset?.type === "image") {
    firstFrameSelect.value = activeAsset.name;
    vidRef2Select.value = activeAsset.name;
  }
};
useLastBtn.onclick = () => {
  if (activeAsset?.type === "image") {
    lastFrameSelect.value = activeAsset.name;
    vidRef3Select.value = activeAsset.name;
  }
};
sendGradeBtn.onclick = () => {
  if (activeAsset?.type === "video") {
    switchTab("grade", activeAsset.name);
  }
};

async function loadCreateAssets(autoAssign = null) {
  const r = await fetch("/api/assets", { cache: "no-store" });
  const d = await r.json();
  installedCheckpoints = d.checkpoints || [];
  hasFl2vaTurboLora = Boolean(d.has_turbo_lora);
  hasPikaRef2vaLora = Boolean(d.has_pika_ref2va_lora);
  const defaultSheet = activeSheetSelect.value || d.images.find(n => n.toLowerCase().includes("sheet")) || "";
  populateSelect(activeSheetSelect, d.images, "(none — text only)", autoAssign?.sheet ?? defaultSheet);
  populateSelect(firstFrameSelect, d.images, "(none — pure T2V)", autoAssign?.first ?? null);
  populateSelect(lastFrameSelect, d.images, "(none — First Frame only)", autoAssign?.last ?? null);
  populateSelect(vidRef1Select, d.images, "(none — pick Character Sheet)", autoAssign?.sheet ?? (vidRef1Select.value || defaultSheet));
  populateSelect(vidRef2Select, d.images, "(none — Sheet only)", autoAssign?.first ?? (vidRef2Select.value || firstFrameSelect.value || null));
  populateSelect(vidRef3Select, d.images, "(none)", autoAssign?.last ?? null);
  populateSelect(vidLora, d.loras, "None (pure speech/base)");
  const prefCkpt = vidCkpt.value || pickPreferredCkpt(vidMode.value);
  populateSelect(vidCkpt, d.checkpoints, "(no H3 checkpoints found)", prefCkpt);
  if (d.has_turbo_lora && !vidSpeed.dataset.userSet && vidMode.value === "fl2va") {
    vidSpeed.value = "turbo8";
  }
  applyVideoModeUI({ autoPickCkpt: false });

  imageGallery.innerHTML = "";
  d.images.forEach(name => {
    const div = document.createElement("div");
    div.className = "thumb" + (activeAsset?.name === name ? " selected" : "");
    div.dataset.name = name;
    div.innerHTML = `<img src="/image/${encodeURIComponent(name)}" loading="lazy" /><div class="tname" title="${name}">${name}</div>`;
    div.onclick = () => showAssetPreview(name, "image");
    imageGallery.appendChild(div);
  });
  if (!activeAsset && d.images.length > 0) {
    showAssetPreview(d.images[0], "image");
  }
}
document.getElementById("refreshAssetsBtn").onclick = () => loadCreateAssets();

async function triggerStill(payload) {
  const r = await fetch("/api/generate-still", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (!r.ok) { jobStatusLine.textContent = "Error: " + (d.error || r.statusText); return; }
  pollJob();
}

genSheetBtn.onclick = () => {
  const prompt = sheetPrompt.value.trim();
  if (!prompt) { alert("Describe the character first."); return; }
  triggerStill({
    mode: "sheet",
    size: "5120x2880",
    ref1: null,
    ref2: null,
    prompt,
    name: sheetName.value.trim() || "char_sheet",
    seed: parseInt(sheetSeed.value, 10) || -1,
  });
};

genF1Btn.onclick = () => {
  const prompt = f1Prompt.value.trim();
  if (!prompt) { alert("Describe the First Frame scene first."); return; }
  triggerStill({
    mode: "first_frame",
    size: frameSize.value,
    ref1: activeSheetSelect.value || null,
    ref2: null,
    prompt,
    name: f1Name.value.trim() || "scene_first",
    seed: parseInt(f1Seed.value, 10) || -1,
  });
};

genF2Btn.onclick = () => {
  const prompt = f2Prompt.value.trim();
  if (!prompt) { alert("Describe the Last Frame scene first."); return; }
  triggerStill({
    mode: "last_frame",
    size: frameSize.value,
    ref1: activeSheetSelect.value || null,
    ref2: firstFrameSelect.value || null,
    prompt,
    name: f2Name.value.trim() || "scene_last",
    seed: parseInt(f2Seed.value, 10) || -1,
  });
};

genVidBtn.onclick = async () => {
  const prompt = vidPrompt.value.trim();
  if (!prompt) { alert("Enter a video prompt first."); return; }
  const mode = vidMode.value || "fl2va";
  const refImages = mode === "ref2va"
    ? [vidRef1Select.value, vidRef2Select.value, vidRef3Select.value].filter(Boolean)
    : [];
  if (mode === "ref2va" && refImages.length === 0) {
    alert("Select at least one Reference Image (e.g. Character Sheet) for Ref2VA mode.");
    return;
  }
  const r = await fetch("/api/generate-video", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      video_mode: mode,
      checkpoint: vidCkpt.value || null,
      speed_mode: vidSpeed.value,
      first_frame: mode === "fl2va" ? (firstFrameSelect.value || null) : null,
      last_frame: mode === "fl2va" ? (lastFrameSelect.value || null) : null,
      ref_images: refImages,
      ref_size: mode === "ref2va" ? (vidRefSize.value || "1920x1088") : null,
      size: vidSize.value,
      frames: parseInt(vidFrames.value, 10),
      audio: vidAudio.value,
      lora: vidLora.value || "none",
      lora_strength: parseFloat(vidLoraStr.value) || 0.6,
      prompt,
      name: vidName.value.trim() || "galdrar_clip",
      seed: parseInt(vidSeed.value, 10) || -1,
    }),
  });
  const d = await r.json();
  if (!r.ok) { jobStatusLine.textContent = "Error: " + (d.error || r.statusText); return; }
  pollJob();
};

cancelJobBtn.onclick = async () => {
  await fetch("/api/job/cancel", { method: "POST" });
  pollJob();
};

async function pollJob() {
  try {
    const r = await fetch("/api/job", { cache: "no-store" });
    const j = await r.json();
    genSheetBtn.disabled = j.running;
    genF1Btn.disabled = j.running;
    genF2Btn.disabled = j.running;
    genVidBtn.disabled = j.running;
    cancelJobBtn.disabled = !j.running;
    if (j.logs && j.logs.length) {
      logBox.textContent = j.logs.join("\n");
      logBox.scrollTop = logBox.scrollHeight;
    }
    if (j.running) {
      jobStatusLine.textContent = `Running ${j.kind} → ${j.output} (${j.elapsed}s)...`;
    } else if (j.output && j.returncode === 0) {
      jobStatusLine.textContent = `Done: ${j.output} in ${j.elapsed}s`;
    } else if (j.error) {
      jobStatusLine.textContent = `Stopped: ${j.error}`;
    }
    if (lastJobRunning && !j.running && j.returncode === 0 && j.output) {
      const assign = {};
      if (j.kind === "sheet") assign.sheet = j.output;
      if (j.kind === "first_frame") assign.first = j.output;
      if (j.kind === "last_frame") assign.last = j.output;
      if (j.kind === "video") latestCreatedVideo = j.output;
      await loadCreateAssets(assign);
      showAssetPreview(j.output, j.kind === "video" ? "video" : "image");
      refreshVram();
    }
    lastJobRunning = j.running;
  } catch {}
}
setInterval(pollJob, 900);
loadCreateAssets();
pollJob();

// ======================== GRADE TAB ========================
const PRESETS = {
  "Raw (Reset)": { contrast: 1.00, brightness: 0.000, saturation: 1.00, gamma: 1.00, shadowTemp: 0.000, midTemp: 0.000, grain: 0, vignette: 0.00 },
  "Cinema Matte": { contrast: 0.87, brightness: 0.020, saturation: 0.89, gamma: 0.96, shadowTemp: -0.025, midTemp: -0.030, grain: 11, vignette: 0.12 },
  "Soft Matte": { contrast: 0.70, brightness: 0.010, saturation: 0.70, gamma: 1.04, shadowTemp: -0.025, midTemp: -0.035, grain: 8, vignette: 0.00 },
  "Gentle De-AI": { contrast: 0.88, brightness: 0.020, saturation: 0.85, gamma: 1.06, shadowTemp: -0.025, midTemp: -0.030, grain: 5, vignette: 0.12 },
  "Nordic Overcast": { contrast: 0.82, brightness: 0.015, saturation: 0.74, gamma: 1.05, shadowTemp: -0.045, midTemp: -0.035, grain: 6, vignette: 0.18 },
  "Kodak Soft Print": { contrast: 0.92, brightness: 0.010, saturation: 0.90, gamma: 1.03, shadowTemp: -0.035, midTemp: 0.015, grain: 6, vignette: 0.15 },
};

const KEYS = ["contrast","brightness","saturation","gamma","shadowTemp","midTemp","grain","vignette"];
const state = { ...PRESETS["Cinema Matte"] };
let wipePos = 0.5;
let holdRaw = false;
let showingTrueFrame = false;

const vid = document.getElementById("vid");
const canvas = document.getElementById("gl");
const trueFrameImg = document.getElementById("trueFrame");
const wipeLine = document.getElementById("wipeLine");
const wipeToggle = document.getElementById("wipeToggle");
const leftBadge = document.getElementById("leftBadge");
const rightBadge = document.getElementById("rightBadge");
const clipSelect = document.getElementById("clipSelect");
const scrub = document.getElementById("scrub");
const timeLabel = document.getElementById("timeLabel");
const playBtn = document.getElementById("playBtn");
const muteBtn = document.getElementById("muteBtn");
const vfBox = document.getElementById("vfBox");
const statusEl = document.getElementById("status");
const exportBtn = document.getElementById("exportBtn");
const trueFrameBtn = document.getElementById("trueFrameBtn");

const gl = canvas.getContext("webgl", { preserveDrawingBuffer: false });
const vsSrc = `
  attribute vec2 a_pos;
  varying vec2 v_uv;
  void main() {
    v_uv = vec2((a_pos.x + 1.0) * 0.5, (1.0 - a_pos.y) * 0.5);
    gl_Position = vec4(a_pos, 0.0, 1.0);
  }
`;
const fsSrc = `
  precision mediump float;
  uniform sampler2D u_tex;
  uniform float u_contrast;
  uniform float u_brightness;
  uniform float u_saturation;
  uniform float u_gamma;
  uniform float u_shadowTemp;
  uniform float u_midTemp;
  uniform float u_grain;
  uniform float u_vignette;
  uniform float u_time;
  uniform float u_wipe;
  uniform float u_raw;
  varying vec2 v_uv;

  float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
  }

  void main() {
    vec3 orig = texture2D(u_tex, v_uv).rgb;
    if (u_raw > 0.5 || v_uv.x < u_wipe) {
      gl_FragColor = vec4(orig, 1.0);
      return;
    }
    float yFull = 0.299 * orig.r + 0.587 * orig.g + 0.114 * orig.b;
    float cb = -0.168736 * orig.r - 0.331264 * orig.g + 0.5 * orig.b;
    float cr =  0.5 * orig.r - 0.418688 * orig.g - 0.081312 * orig.b;

    float yLim = (16.0 + 219.0 * yFull) / 255.0;
    yLim = clamp((yLim - 0.5) * u_contrast + 0.5 + u_brightness, 0.0, 1.0);
    yLim = pow(max(yLim, 0.0001), 1.0 / u_gamma);
    float yOut = clamp((yLim * 255.0 - 16.0) / 219.0, 0.0, 1.0);

    float cbOut = clamp(cb * u_saturation, -0.5, 0.5);
    float crOut = clamp(cr * u_saturation, -0.5, 0.5);

    vec3 c = vec3(
      yOut + 1.402 * crOut,
      yOut - 0.344136 * cbOut - 0.714136 * crOut,
      yOut + 1.772 * cbOut
    );
    c = clamp(c, 0.0, 1.0);

    // Exact ffmpeg vf_colorbalance.c pixel-lightness weights: l = max + min
    float l = max(c.r, max(c.g, c.b)) + min(c.r, min(c.g, c.b));
    float sW = clamp((0.333 - l) * 4.0 + 0.5, 0.0, 1.0) * 0.7;
    float mW = clamp((l - 0.333) * 4.0 + 0.5, 0.0, 1.0)
             * clamp((1.0 - l - 0.333) * 4.0 + 0.5, 0.0, 1.0) * 0.7;
    c.r = clamp(c.r + u_shadowTemp * sW + u_midTemp * mW, 0.0, 1.0);
    c.b = clamp(c.b - u_shadowTemp * sW - u_midTemp * mW, 0.0, 1.0);

    if (u_vignette > 0.001) {
      vec2 d = (v_uv - 0.5) * 2.0;
      float r = length(d) * 0.7071;
      float vig = pow(cos(min(r * (0.62 * u_vignette), 1.5707)), 4.0);
      c *= vig;
    }

    if (u_grain > 0.05) {
      float n = (hash13(vec3(gl_FragCoord.xy, fract(u_time * 24.0) * 100.0)) - 0.5);
      c += n * (u_grain / 255.0) * 3.0;
    }
    gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
  }
`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
gl.useProgram(prog);

const buf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, buf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const posLoc = gl.getAttribLocation(prog, "a_pos");
gl.enableVertexAttribArray(posLoc);
gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

const tex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

const U = {};
["contrast","brightness","saturation","gamma","shadowTemp","midTemp","grain","vignette","time","wipe","raw"]
  .forEach(k => U[k] = gl.getUniformLocation(prog, "u_" + k));

function clearTrueFrame() {
  if (!showingTrueFrame) return;
  showingTrueFrame = false;
  trueFrameImg.style.display = "none";
  rightBadge.textContent = "GRADED (LIVE)";
}

function buildVfString() {
  const p = state;
  const parts = [
    `eq=contrast=${p.contrast.toFixed(2)}:brightness=${p.brightness.toFixed(3)}:saturation=${p.saturation.toFixed(2)}:gamma=${p.gamma.toFixed(2)}`
  ];
  if (Math.abs(p.shadowTemp) > 0.001 || Math.abs(p.midTemp) > 0.001) {
    parts.push(`colorbalance=rs=${p.shadowTemp.toFixed(3)}:bs=${(-p.shadowTemp).toFixed(3)}:rm=${p.midTemp.toFixed(3)}:bm=${(-p.midTemp).toFixed(3)}`);
  }
  if (p.vignette > 0.005) {
    parts.push(`vignette=angle=${(0.62 * p.vignette).toFixed(3)}`);
  }
  if (p.grain > 0) {
    parts.push(`noise=alls=${Math.round(p.grain)}:allf=t+u`);
  }
  return parts.join(",");
}

function syncUI(activePreset = null) {
  KEYS.forEach(k => {
    const el = document.getElementById(k);
    el.value = state[k];
    const fmt = k === "grain" ? String(Math.round(state[k]))
      : (k === "brightness" || k === "shadowTemp" || k === "midTemp") ? state[k].toFixed(3)
      : state[k].toFixed(2);
    document.getElementById(k + "Val").textContent = fmt;
  });
  vfBox.textContent = buildVfString();
  document.querySelectorAll("#presetGrid button").forEach(b => {
    b.classList.toggle("active", b.dataset.name === activePreset);
  });
  clearTrueFrame();
}

const presetGrid = document.getElementById("presetGrid");
Object.entries(PRESETS).forEach(([name, vals]) => {
  const b = document.createElement("button");
  b.textContent = name;
  b.dataset.name = name;
  b.onclick = () => { Object.assign(state, vals); syncUI(name); };
  presetGrid.appendChild(b);
});

KEYS.forEach(k => {
  document.getElementById(k).addEventListener("input", e => {
    state[k] = parseFloat(e.target.value);
    syncUI(null);
  });
});

function updateWipeVisual() {
  const active = wipeToggle.checked && !holdRaw && !showingTrueFrame;
  wipeLine.style.display = active ? "block" : "none";
  leftBadge.style.display = (active || holdRaw) ? "block" : "none";
  leftBadge.textContent = holdRaw ? "ORIGINAL (SPACE)" : "ORIGINAL";
  if (active) {
    const rect = canvas.getBoundingClientRect();
    const vp = document.getElementById("viewport").getBoundingClientRect();
    wipeLine.style.left = (rect.left - vp.left + rect.width * wipePos) + "px";
  }
}

let draggingWipe = false;
const vp = document.getElementById("viewport");
function setWipeFromEvent(e) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0) return;
  wipePos = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  updateWipeVisual();
}
vp.addEventListener("pointerdown", e => {
  if (!wipeToggle.checked || showingTrueFrame) return;
  draggingWipe = true;
  setWipeFromEvent(e);
});
window.addEventListener("pointermove", e => { if (draggingWipe) setWipeFromEvent(e); });
window.addEventListener("pointerup", () => { draggingWipe = false; });
wipeToggle.addEventListener("change", updateWipeVisual);

window.addEventListener("keydown", e => {
  if (!gradeView.classList.contains("active")) return;
  if (e.code === "Space" && e.target.tagName !== "INPUT" && e.target.tagName !== "SELECT" && e.target.tagName !== "TEXTAREA") {
    e.preventDefault();
    holdRaw = true;
    updateWipeVisual();
  }
});
window.addEventListener("keyup", e => {
  if (e.code === "Space") { holdRaw = false; updateWipeVisual(); }
});

playBtn.onclick = () => {
  if (vid.paused) { vid.play(); playBtn.textContent = "Pause"; }
  else { vid.pause(); playBtn.textContent = "Play"; }
};
muteBtn.onclick = () => {
  vid.muted = !vid.muted;
  muteBtn.textContent = vid.muted ? "Unmute" : "Mute";
};
scrub.addEventListener("input", () => {
  if (vid.duration) vid.currentTime = parseFloat(scrub.value) * vid.duration;
  clearTrueFrame();
});

async function loadClips(selectName = null, pickNewest = false) {
  const res = await fetch("/api/clips", { cache: "no-store" });
  const data = await res.json();
  const prev = selectName || (pickNewest ? null : loadedClipName);
  clipSelect.innerHTML = "";
  data.clips.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    clipSelect.appendChild(opt);
  });
  const chosen = (prev && data.clips.includes(prev)) ? prev : data.clips[0];
  if (chosen) {
    clipSelect.value = chosen;
    if (loadedClipName !== chosen || pickNewest) {
      loadVideo(chosen);
    } else if (gradeView.classList.contains("active") && vid.paused) {
      vid.play().catch(() => {});
    }
  }
}

function loadVideo(name) {
  clearTrueFrame();
  loadedClipName = name;
  vid.src = "/video/" + encodeURIComponent(name) + "?t=" + Date.now();
  vid.load();
  if (gradeView.classList.contains("active")) {
    vid.play().then(() => { playBtn.textContent = "Pause"; }).catch(() => { playBtn.textContent = "Play"; });
  }
}

clipSelect.addEventListener("change", () => loadVideo(clipSelect.value));
document.getElementById("refreshBtn").onclick = () => {
  statusEl.className = "status";
  statusEl.textContent = "Refreshed clip list (loaded newest).";
  loadClips(null, true);
};

document.getElementById("copyBtn").onclick = async () => {
  await navigator.clipboard.writeText(buildVfString());
  statusEl.className = "status ok";
  statusEl.textContent = "Copied ffmpeg -vf filter string.";
};

trueFrameBtn.onclick = async () => {
  if (showingTrueFrame) { clearTrueFrame(); updateWipeVisual(); return; }
  const clip = clipSelect.value;
  if (!clip) return;
  trueFrameBtn.disabled = true;
  statusEl.className = "status";
  statusEl.textContent = "Rendering exact FFmpeg frame...";
  try {
    const res = await fetch("/api/preview-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clip, time: vid.currentTime || 0, params: state })
    });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    trueFrameImg.src = URL.createObjectURL(blob);
    trueFrameImg.style.display = "block";
    showingTrueFrame = true;
    rightBadge.textContent = "TRUE FFMPEG FRAME (move slider to exit)";
    updateWipeVisual();
    statusEl.className = "status ok";
    statusEl.textContent = "Showing exact FFmpeg output frame.";
  } catch (err) {
    statusEl.className = "status err";
    statusEl.textContent = "Preview failed: " + err.message;
  } finally {
    trueFrameBtn.disabled = false;
  }
};

exportBtn.onclick = async () => {
  const clip = clipSelect.value;
  if (!clip) return;
  exportBtn.disabled = true;
  statusEl.className = "status";
  statusEl.textContent = "Exporting via FFmpeg (yuv420p, audio copied)...";
  try {
    const res = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clip, params: state })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Export failed");
    statusEl.className = "status ok";
    statusEl.textContent = "Saved: " + data.filename + " (" + data.seconds + "s)";
    await loadClips(clip, false);
  } catch (err) {
    statusEl.className = "status err";
    statusEl.textContent = "Error: " + err.message;
  } finally {
    exportBtn.disabled = false;
  }
};

function renderFrame(ts) {
  if (gradeView.classList.contains("active") && vid.readyState >= 2 && vid.videoWidth > 0) {
    if (canvas.width !== vid.videoWidth || canvas.height !== vid.videoHeight) {
      canvas.width = vid.videoWidth;
      canvas.height = vid.videoHeight;
      gl.viewport(0, 0, canvas.width, canvas.height);
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, vid);
    gl.uniform1f(U.contrast, state.contrast);
    gl.uniform1f(U.brightness, state.brightness);
    gl.uniform1f(U.saturation, state.saturation);
    gl.uniform1f(U.gamma, state.gamma);
    gl.uniform1f(U.shadowTemp, state.shadowTemp);
    gl.uniform1f(U.midTemp, state.midTemp);
    gl.uniform1f(U.grain, state.grain);
    gl.uniform1f(U.vignette, state.vignette);
    gl.uniform1f(U.time, ts * 0.001);
    gl.uniform1f(U.wipe, wipeToggle.checked ? wipePos : 0.0);
    gl.uniform1f(U.raw, holdRaw ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    if (vid.duration) {
      scrub.value = (vid.currentTime / vid.duration).toFixed(4);
      timeLabel.textContent = vid.currentTime.toFixed(2) + " / " + vid.duration.toFixed(2) + "s";
    }
    updateWipeVisual();
  }
  requestAnimationFrame(renderFrame);
}

syncUI("Cinema Matte");
requestAnimationFrame(renderFrame);
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/vram":
            self._send_json(200, get_vram_info())
            return

        if parsed.path == "/api/llm/status":
            qs = urllib.parse.parse_qs(parsed.query)
            force = qs.get("refresh", ["0"])[0] == "1"
            self._send_json(200, ollama_list_models(force=force))
            return

        if parsed.path == "/api/job":
            self._send_json(200, job_snapshot())
            return

        if parsed.path == "/api/clips":
            root = _outputs_dir()
            clips = sorted(
                [
                    p.name
                    for p in root.iterdir()
                    if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
                ],
                key=lambda n: (root / n).stat().st_mtime,
                reverse=True,
            )
            self._send_json(200, {"clips": clips})
            return

        if parsed.path == "/api/assets":
            root = _outputs_dir()
            images = sorted(
                [
                    p.name
                    for p in root.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                    and not p.name.startswith("_")
                ],
                key=lambda n: (root / n).stat().st_mtime,
                reverse=True,
            )
            ldir = _loras_dir()
            loras = sorted(
                [
                    p.name
                    for p in ldir.iterdir()
                    if p.is_file() and p.suffix.lower() == ".safetensors"
                ]
                if ldir.is_dir()
                else []
            )
            ddir = _diffusion_dir()
            checkpoints = sorted(
                [
                    p.name
                    for p in ddir.iterdir()
                    if p.is_file()
                    and p.suffix.lower() == ".safetensors"
                    and ("h3" in p.name.lower() or "minimax" in p.name.lower() or "viggle" in p.name.lower())
                    and "image" not in p.name.lower()
                ]
                if ddir.is_dir()
                else []
            )
            self._send_json(
                200,
                {
                    "images": images,
                    "loras": loras,
                    "checkpoints": checkpoints,
                    "has_turbo_lora": TURBO_8STEP_LORA in loras,
                    "has_pika_ref2va_lora": PIKA_REF2VA_LORA in loras,
                },
            )
            return

        if parsed.path.startswith("/image/"):
            name = urllib.parse.unquote(parsed.path[len("/image/"):])
            try:
                path = _safe_image_path(name)
            except (ValueError, FileNotFoundError):
                self.send_error(404)
                return
            ctype = mimetypes.guess_type(str(path))[0] or "image/png"
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path.startswith("/video/"):
            name = urllib.parse.unquote(parsed.path[len("/video/"):])
            try:
                path = _safe_video_path(name)
            except (ValueError, FileNotFoundError):
                self.send_error(404)
                return
            size = path.stat().st_size
            ctype = mimetypes.guess_type(str(path))[0] or "video/mp4"
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                    end = min(end, size - 1)
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with path.open("rb") as f:
                        f.seek(start)
                        self.wfile.write(f.read(length))
                    return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with path.open("rb") as f:
                self.wfile.write(f.read())
            return

        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/free-comfyui":
            try:
                base = str(CFG.get("comfyui_url") or "").rstrip("/")
                req = urllib.request.Request(
                    f"{base}/free",
                    data=b'{"unload_models":true,"free_memory":true}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5):
                    pass
                self._send_json(200, {"ok": True})
            except Exception as exc:
                self._send_json(200, {"ok": False, "error": str(exc)})
            return

        if parsed.path == "/api/job/cancel":
            self._send_json(200, {"cancelled": cancel_tela_job()})
            return

        if parsed.path == "/api/llm/unload":
            body = self._read_json()
            self._send_json(200, {"ok": ollama_unload_model(body.get("model"))})
            return

        if parsed.path == "/api/llm/direct":
            try:
                body = self._read_json()
                self._send_json(200, ollama_direct_prompt(body))
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if parsed.path == "/api/generate-still":
            try:
                tela_bin = _require_tela()
                body = self._read_json()
                mode = body.get("mode", "frame")
                size = body.get("size", "2560x1440")
                if size not in ALLOWED_STILL_SIZES:
                    raise ValueError(f"Unsupported size: {size}")
                raw_prompt = (body.get("prompt") or "").strip()
                if not raw_prompt:
                    raise ValueError("Prompt is empty")
                if mode == "sheet" and "character sheet" not in raw_prompt.lower() and "turnaround" not in raw_prompt.lower():
                    prompt_text = (
                        "Wide 16:9 studio character sheet on a neutral mid-grey backdrop, "
                        f"three side-by-side views of the same subject ({raw_prompt}): "
                        "left front full body, center back full body, right tight face portrait, "
                        "even softbox studio lighting, 85mm lens."
                    )
                elif mode == "first_frame" and body.get("ref1") and "<Picture 1>" not in raw_prompt:
                    prompt_text = (
                        "Cinematic 35mm film still of the subject from <Picture 1>, "
                        f"preserving exact face, hair, build, and outfit: {raw_prompt}"
                    )
                elif mode == "last_frame" and body.get("ref1") and body.get("ref2") and "<Picture 2>" not in raw_prompt:
                    prompt_text = (
                        "Same camera lens, location, floor surface, and lighting from <Picture 2>, "
                        "featuring the exact subject from <Picture 1> preserving face, hair, and outfit: "
                        f"{raw_prompt}"
                    )
                elif mode == "last_frame" and body.get("ref1") and "<Picture 1>" not in raw_prompt:
                    prompt_text = (
                        "Cinematic 35mm film still of the subject from <Picture 1>, "
                        f"preserving exact face, hair, build, and outfit: {raw_prompt}"
                    )
                else:
                    prompt_text = raw_prompt

                seed = int(body.get("seed", -1))
                slug = _sanitize_slug(body.get("name", ""), "still")
                stamp = datetime.datetime.now().strftime("%H%M%S")
                out_name = f"{slug}_{stamp}.png"
                out_path = _outputs_dir() / out_name
                pdir = _prompts_dir()
                pdir.mkdir(parents=True, exist_ok=True)
                pfile = pdir / f"{slug}_{stamp}.txt"
                pfile.write_text(prompt_text + "\n", encoding="utf-8")

                cmd = [
                    tela_bin, "render",
                    "--models", str(_models_dir()),
                    "--checkpoint", "minimax-h3-image-int4.safetensors",
                    "--quant", "dit=w4a8",
                    "--lora", "none",
                    "--image-vae", "auto",
                    "--size", size,
                    "--seed", str(seed),
                ]
                for rk in ("ref1", "ref2"):
                    rv = body.get(rk)
                    if rv:
                        rp = _safe_image_path(rv)
                        cmd.extend(["--ref", f"{rp}:1920x1088"])
                cmd.extend(["--prompt", f"@{pfile}", "-o", str(out_path)])
                job_kind = mode if mode in {"sheet", "first_frame", "last_frame"} else "still"
                start_tela_job(job_kind, cmd, out_name)
                self._send_json(200, {"ok": True, "output": out_name})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if parsed.path == "/api/generate-video":
            try:
                tela_bin = _require_tela()
                body = self._read_json()
                size = body.get("size", "1280x704")
                if size not in ALLOWED_VIDEO_SIZES:
                    raise ValueError(f"Unsupported video size: {size}")
                frames = int(body.get("frames", 124))
                if frames not in ALLOWED_FRAMES:
                    raise ValueError(f"Unsupported frame count: {frames}")
                audio = body.get("audio", "generate")
                if audio not in {"generate", "none"}:
                    raise ValueError("Invalid audio mode")
                prompt_text = (body.get("prompt") or "").strip()
                if not prompt_text:
                    raise ValueError("Prompt is empty")
                seed = int(body.get("seed", -1))
                lora_name = _safe_lora_name(body.get("lora", "none"))
                lora_str = _clamp(body.get("lora_strength", 0.6), 0.1, 1.5)
                slug = _sanitize_slug(body.get("name", ""), "galdrar_clip")
                stamp = datetime.datetime.now().strftime("%H%M%S")
                out_name = f"{slug}_{stamp}.mp4"
                out_path = _outputs_dir() / out_name
                pdir = _prompts_dir()
                pdir.mkdir(parents=True, exist_ok=True)
                pfile = pdir / f"{slug}_{stamp}.txt"
                pfile.write_text(prompt_text + "\n", encoding="utf-8")

                video_mode = str(body.get("video_mode") or "fl2va").strip().lower()
                if video_mode not in {"fl2va", "ref2va"}:
                    raise ValueError(f"Unsupported video mode: {video_mode}")

                ckpt_default = (
                    "minimax-h3-ref2va-int4.safetensors"
                    if video_mode == "ref2va"
                    else "minimax-h3-fl2va-int4.safetensors"
                )
                ckpt_raw = body.get("checkpoint") or ckpt_default
                ckpt = _safe_checkpoint_name(ckpt_raw)
                dit_quant = _infer_dit_quant(ckpt)
                speed_mode = body.get("speed_mode", "quality25")
                if speed_mode not in {"turbo8", "pika6", "quality25"}:
                    raise ValueError("Invalid speed mode")
                if video_mode == "ref2va" and speed_mode == "turbo8":
                    raise ValueError(
                        "Turbo 8-Step LoRA is FL2VA-only. Switch to Quality 25-Step (or Pika 6-Step Ref2VA LoRA)."
                    )
                if video_mode == "fl2va" and speed_mode == "pika6":
                    raise ValueError(
                        "Pika 6-Step LoRA is Ref2VA-only. Switch to Turbo 8-Step or Quality 25-Step."
                    )

                ref_paths: list[Path] = []
                if video_mode == "ref2va":
                    raw_refs = body.get("ref_images") or []
                    if not isinstance(raw_refs, list):
                        raise ValueError("ref_images must be a list")
                    for rv in raw_refs[:3]:
                        if rv:
                            ref_paths.append(_safe_image_path(str(rv)))
                    if not ref_paths:
                        raise ValueError(
                            "Select at least one Reference Image (e.g. Character Sheet) for Ref2VA mode."
                        )
                    ref_size = str(body.get("ref_size") or "1920x1088").strip()
                    if ref_size not in ALLOWED_REF_SIZES:
                        raise ValueError(f"Unsupported ref_size: {ref_size}")

                lora_suffix = ":branch" if dit_quant in {"w4a8", "nvfp4"} else ""

                cmd = [
                    tela_bin, "render",
                    "--models", str(_models_dir()),
                    "--checkpoint", ckpt,
                    "--quant", f"dit={dit_quant}",
                    "--quant", "vae-video-dec=int8",
                    "--quant", "text=int4",
                    "--cuda-graph", "auto",
                    "--spark", "on", "--spark-topk", "0.15", "--spark-warmup", "0.12",
                    "--lora", "none",
                ]
                if speed_mode == "turbo8":
                    if not (_loras_dir() / TURBO_8STEP_LORA).is_file():
                        raise FileNotFoundError(
                            f"Turbo 8-step LoRA not installed ({TURBO_8STEP_LORA}). "
                            "Download it from lightx2v/Minimax-h3-Turbo or switch to Quality 25-Step."
                        )
                    cmd.extend(["--lora", f"{TURBO_8STEP_LORA}:1.0{lora_suffix}"])
                elif speed_mode == "pika6":
                    if not (_loras_dir() / PIKA_REF2VA_LORA).is_file():
                        raise FileNotFoundError(
                            f"Pika 6-step Ref2VA LoRA not installed ({PIKA_REF2VA_LORA}). "
                            "Switch to Quality 25-Step or install the Pika Ref2VA LoRA."
                        )
                    cmd.extend(["--lora", f"{PIKA_REF2VA_LORA}:1.0{lora_suffix}"])
                else:
                    cmd.extend(["--step-cache", "tea", "--step-cache-thresh", "0.30"])
                if lora_name:
                    cmd.extend(["--lora", f"{lora_name}:{lora_str:.2f}{lora_suffix}"])
                if speed_mode == "turbo8":
                    cmd.extend([
                        "--sampler", "euler", "--cfg", "1.0", "--shift", "6/3",
                        "--knots", TURBO_8STEP_KNOTS,
                    ])
                elif speed_mode == "pika6":
                    cmd.extend([
                        "--sampler", "lcm", "--cfg", "1.0", "--shift", "12/3",
                        "--knots", PIKA_REF2VA_KNOTS,
                    ])
                else:
                    shift = "12/3" if video_mode == "ref2va" else "6/3"
                    cmd.extend(["--sampler", "euler", "--cfg", "1.0", "--steps", "25", "--shift", shift])
                cmd.extend([
                    "--size", size, "--frames", str(frames),
                    "--audio", audio, "--seed", str(seed),
                ])
                if video_mode == "ref2va":
                    cmd.extend(["--ref-cache", "auto"])
                    for rp in ref_paths:
                        cmd.extend(["--ref", f"{rp}:{ref_size}"])
                else:
                    if body.get("first_frame"):
                        fp = _safe_image_path(body["first_frame"])
                        cmd.extend(["--first-frame", str(fp)])
                    if body.get("last_frame"):
                        lp = _safe_image_path(body["last_frame"])
                        cmd.extend(["--last-frame", str(lp)])
                cmd.extend(["--prompt", f"@{pfile}", "-o", str(out_path)])
                start_tela_job("video", cmd, out_name)
                self._send_json(200, {"ok": True, "output": out_name})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if parsed.path == "/api/preview-frame":
            try:
                ffmpeg_bin = _require_ffmpeg()
                body = self._read_json()
                src = _safe_video_path(body.get("clip", ""))
                t = max(0.0, float(body.get("time", 0.0)))
                vf = build_vf(body.get("params", {}))
                cmd = [
                    ffmpeg_bin, "-v", "error",
                    "-ss", f"{t:.3f}", "-i", str(src),
                    "-vf", vf, "-vframes", "1",
                    "-f", "image2pipe", "-vcodec", "png", "pipe:1",
                ]
                proc = subprocess.run(cmd, capture_output=True, timeout=30)
                if proc.returncode != 0 or not proc.stdout:
                    raise RuntimeError(proc.stderr.decode("utf-8", "ignore") or "ffmpeg error")
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(proc.stdout)))
                self.end_headers()
                self.wfile.write(proc.stdout)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if parsed.path == "/api/export":
            try:
                ffmpeg_bin = _require_ffmpeg()
                body = self._read_json()
                src = _safe_video_path(body.get("clip", ""))
                vf = build_vf(body.get("params", {}))
                stamp = datetime.datetime.now().strftime("%H%M%S")
                out_name = f"{src.stem}_grade_{stamp}.mp4"
                out_path = _outputs_dir() / out_name
                t0 = datetime.datetime.now()
                cmd = [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-i", str(src),
                    "-vf", vf,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15",
                    "-c:a", "copy",
                    str(out_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, timeout=300)
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr.decode("utf-8", "ignore") or "ffmpeg error")
                secs = (datetime.datetime.now() - t0).total_seconds()
                self._send_json(200, {"ok": True, "filename": out_name, "seconds": f"{secs:.1f}", "vf": vf})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        self.send_error(404)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    ap = argparse.ArgumentParser(description="Galdrar Mini — local web studio for sfumato-ai/tela")
    ap.add_argument("--host", default=HOST, help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=PORT, help="Bind port (default: 8787)")
    ap.add_argument("--tela-bin", default=None, help="Path to tela binary (default: auto-detect on PATH)")
    ap.add_argument("--models", default=None, help="Models directory (default: $TELA_MODELS or ~/.tela/models)")
    ap.add_argument("--outputs", default=None, help="Outputs folder (default: ./outputs)")
    ap.add_argument("--comfyui-url", default="http://127.0.0.1:8188", help="Optional local ComfyUI URL for VRAM free button")
    ap.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        help="Optional local Ollama URL for Vision Director prompt writer (default: http://127.0.0.1:11434)",
    )
    args = ap.parse_args()

    out_dir = Path(args.outputs).expanduser().resolve() if args.outputs else (Path.cwd() / "outputs").resolve()
    CFG["tela_bin"] = _resolve_tela_bin(args.tela_bin)
    CFG["ffmpeg_bin"] = shutil.which("ffmpeg")
    CFG["models_dir"] = _resolve_models_dir(args.models)
    CFG["outputs_dir"] = out_dir
    CFG["prompts_dir"] = (out_dir.parent / ".prompts").resolve()
    CFG["comfyui_url"] = args.comfyui_url
    ollama_url = str(args.ollama_url).strip()
    if ollama_url and not ollama_url.startswith(("http://", "https://")):
        ollama_url = "http://" + ollama_url
    CFG["ollama_url"] = ollama_url

    out_dir.mkdir(parents=True, exist_ok=True)
    Path(CFG["prompts_dir"]).mkdir(parents=True, exist_ok=True)

    print(f"Galdrar Mini running at http://{args.host}:{args.port}/")
    print(f"  tela:    {CFG['tela_bin'] or 'NOT FOUND (install sfumato-ai/tela or pass --tela-bin)'}")
    print(f"  ffmpeg:  {CFG['ffmpeg_bin'] or 'NOT FOUND (install ffmpeg for Grade & Export)'}")
    print(f"  ollama:  {CFG['ollama_url']} (optional Vision Director)")
    print(f"  models:  {CFG['models_dir']}")
    print(f"  outputs: {CFG['outputs_dir']}")
    print("Press Ctrl+C to stop.")

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
