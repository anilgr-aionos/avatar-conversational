# api_persistent.py
import os,subprocess
import shutil
import uuid
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import traceback
from fastapi import Body
import requests
app = FastAPI(title="MuseTalk Persistent Avatar API")
#from openai import OpenAI
import os

from fastapi import WebSocket, WebSocketDisconnect
import cv2
import base64
import asyncio
from dotenv import load_dotenv
from fastapi.staticfiles import StaticFiles

# Mount static folder so /static/index.html is accessible
app.mount("/static", StaticFiles(directory="static"), name="static")
load_dotenv()  # loads .env file

#OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
#if not OPENAI_API_KEY:
#    raise RuntimeError("OPENAI_API_KEY not found in .env file")

#openai_client = OpenAI(api_key=OPENAI_API_KEY)
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
# ==================== CONFIG ====================
CONFIG_YAML     = "short_bengal.yaml"                  # your YAML file
AVATAR_KEY      = "short_bengal"                       # key in YAML
RESULT_BASE_DIR = "results/api_persistent"             # where temp results go
TEMP_AUDIO_DIR  = "/tmp/musetalk_persistent"           # temp uploaded audios

os.makedirs(RESULT_BASE_DIR, exist_ok=True)
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

# ==================== IMPORT MUSE ====================
import scripts.realtime_inference as muse

# ==================== STARTUP: LOAD EVERYTHING ONCE ====================
print("=== Loading MuseTalk models ONCE at startup ===")
muse.load_models(
    gpu_id=0,                   # change to 1 if you want GPU 1 (after fixing visibility)
    version="v15",
    left_cheek_width=90,
    right_cheek_width=90
)
print("=== Models loaded successfully ===")

# Create the avatar instance (now safe)
avatar = muse.get_avatar(AVATAR_KEY, CONFIG_YAML)
print(f"=== Avatar '{AVATAR_KEY}' ready ===")
print("=== MuseTalk Persistent Server Ready ===")

#===============================TTS SRVAM=============
def generate_sarvam_tts(text: str, output_path: str, voice="en-IN"):
    headers = {
        "Authorization": f"Bearer {SARVAM_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "text": text,
        "voice": voice,       # depends on Sarvam supported voices
        "format": "wav"
    }

    response = requests.post(SARVAM_TTS_URL, json=payload, headers=headers)
    print("Sarvam response size:", len(response.content))
    if response.status_code != 200:
        raise Exception(f"Sarvam TTS failed: {response.text}")

    data = response.json()
    if "audios" not in data or len(data["audios"]) == 0:
        raise Exception(f"Invalid Sarvam response: {data}")

    audio_base64 = data["audios"][0]

    audio_bytes = base64.b64decode(audio_base64)

    # Save audio file
    with open(output_path, "wb") as f:
        f.write(audio_bytes)
    print("Saved real audio:", output_path)

def normalize_audio(input_path: str):
    temp_fixed = input_path.replace(".wav", "_fixed.wav")

    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", "16000",
        temp_fixed
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if result.returncode != 0:
        print("FFMPEG FAILED:")
        print(result.stderr.decode())
        raise RuntimeError("Audio normalization failed")

    if not os.path.exists(temp_fixed):
        raise RuntimeError("Normalized file not created")

    os.replace(temp_fixed, input_path)

# ==================== ENDPOINT ====================
from fastapi import HTTPException

GENERATED_VIDEOS_DIR = "results/v15/avatars/short_bengal/vid_output"

@app.get("/generated-videos/{filename}")
async def serve_generated_video(filename: str):
    video_path = os.path.join(GENERATED_VIDEOS_DIR, filename)
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=filename,
        headers={"Cache-Control": "no-cache"}
    )


@app.post("/audio-avatar")
async def audio_to_avatar(audio: UploadFile = File(...)):
    unique_id = uuid.uuid4().hex[:12]

    # Sanitize filename
    import re
    original_name = audio.filename
    safe_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', original_name)
    safe_name = safe_name[:100]  # prevent very long names

    temp_audio_path = os.path.join(TEMP_AUDIO_DIR, f"{unique_id}_{safe_name}")

    print(f"[REQUEST {unique_id}] Original: {original_name} → Sanitized: {safe_name}")
    print(f"[REQUEST {unique_id}] Saving audio to: {temp_audio_path}")

    try:
        with open(temp_audio_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)
    except Exception as e:
        print(f"[REQUEST {unique_id}] Save failed: {e}")
        raise HTTPException(500, f"Cannot save audio: {str(e)}")

    result_dir = os.path.join(RESULT_BASE_DIR, unique_id)
    os.makedirs(result_dir, exist_ok=True)

    try:
        print(f"[REQUEST {unique_id}] Starting inference...")
        avatar.inference(
            audio_path=temp_audio_path,
            out_vid_name=f"avatar_{unique_id}",
            fps=20,
            batch_size=32,
            skip_save_images=False  # keep saving for now
        )
        print(f"[REQUEST {unique_id}] Inference completed")
    except Exception as e:
        print(f"[REQUEST {unique_id}] Inference crashed:")
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {str(e)}")

    # Find video (same as before)
    output_video = None
    vid_output_dir = avatar.video_out_path

    if os.path.exists(vid_output_dir):
        mp4_files = [f for f in os.listdir(vid_output_dir) if f.endswith(".mp4")]
        if mp4_files:
            mp4_files.sort(key=lambda f: os.path.getmtime(os.path.join(vid_output_dir, f)), reverse=True)
            output_video = os.path.join(vid_output_dir, mp4_files[0])
            print(f"[REQUEST {unique_id}] Found: {output_video}")
        else:
            print(f"[REQUEST {unique_id}] No MP4 in {vid_output_dir}")
            print("Files:", os.listdir(vid_output_dir))

    if not output_video:
        raise HTTPException(500, "Video not generated")

    return FileResponse(
        path=output_video,
        media_type="video/mp4",
        filename=f"avatar_{unique_id}.mp4"
    )
    # Optional: clean up after sending
    # try:
    #     os.remove(temp_audio_path)
    #     # os.remove(output_video)  # if you don't want to keep copies
    # except:
    #     pass

@app.post("/text-avatar")
async def text_to_avatar(
    payload: dict = Body(...),
):
    """
    Input JSON example:
    {
        "text": "Hello, this is a test message. How are you today?",
        "voice": "nova"           // female voices: nova, shimmer, alloy (nova is often preferred)
    }
    Returns: avatar MP4 video
    """
    unique_id = uuid.uuid4().hex[:12]
    text = payload.get("text")
    voice = payload.get("voice", "nova")  # default to nova (female-sounding)

    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if not text.strip():
        raise HTTPException(status_code=400, detail="text cannot be empty")

    print(f"[TEXT-AVATAR {unique_id}] Text received (len={len(text)}): {text[:80]}...")

    # ── 1. Text → TTS (OpenAI) ──
    temp_audio_path = os.path.join(TEMP_AUDIO_DIR, f"{unique_id}_tts.wav")

    try:
        print(f"[TEXT-AVATAR {unique_id}] Calling OpenAI TTS with voice={voice}...")
       # response = openai_client.audio.speech.create(
       #     model="tts-1",           # or "tts-1-hd" if you want higher quality (slower)
       #     voice=voice,             # female options: alloy, echo, fable, onyx, nova, shimmer
       #     input=text,
       #     response_format="wav"    # WAV is easier for MuseTalk
       # )

       # response.stream_to_file(temp_audio_path)
        generate_sarvam_tts(text, temp_audio_path)
        normalize_audio(temp_audio_path)
        print(f"[TEXT-AVATAR {unique_id}] TTS audio saved: {temp_audio_path}")

    except Exception as e:
        print(f"[TEXT-AVATAR {unique_id}] TTS failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")

    # ── 2. Audio → Avatar generation (reuse existing logic) ──
    result_dir = os.path.join(RESULT_BASE_DIR, unique_id)
    os.makedirs(result_dir, exist_ok=True)

    try:
        print(f"[TEXT-AVATAR {unique_id}] Starting MuseTalk inference...")
        avatar.inference(
            audio_path=temp_audio_path,
            out_vid_name=f"avatar_{unique_id}",
            fps=25,
            skip_save_images=False   # set False to save for debug; True for max speed
        )
        print(f"[TEXT-AVATAR {unique_id}] Inference completed")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Avatar generation failed: {str(e)}")

    # ── 3. Find & return the generated video ──
    output_video = None
    vid_output_dir = avatar.video_out_path

    if os.path.exists(vid_output_dir):
        mp4_files = [f for f in os.listdir(vid_output_dir) if f.endswith(".mp4")]
        if mp4_files:
            # Sort by modification time (latest first)
            mp4_files.sort(key=lambda f: os.path.getmtime(os.path.join(vid_output_dir, f)), reverse=True)
            output_video = os.path.join(vid_output_dir, mp4_files[0])
            print(f"[TEXT-AVATAR {unique_id}] Returning video: {output_video}")

    if not output_video or not os.path.exists(output_video):
        print(f"[TEXT-AVATAR {unique_id}] Video not found in {vid_output_dir}")
        raise HTTPException(status_code=500, detail="Avatar video not generated")

    return FileResponse(
        path=output_video,
        media_type="video/mp4",
        filename=f"avatar_{unique_id}.mp4"
    )
import time

import time  # Make sure this is at the top

@app.post("/benchmark-avatar")
async def benchmark_avatar(payload: dict = Body(...)):
    """
    Benchmark endpoint for Postman / testing
    Returns video + detailed timings + estimated frame count in header X-Benchmark-Timings
    """
    start_total = time.time()

    unique_id = uuid.uuid4().hex[:12]
    text = payload.get("text")
    voice = payload.get("voice", "nova")
    batch_size = int(payload.get("batch_size", 32))

    if not text:
        raise HTTPException(400, "text is required")

    print(f"[BENCH {unique_id}] START | text: {text[:60]}... | batch: {batch_size}")

    timings = {
        "total": 0,
        "tts": 0,
        "inference": 0,
        "stitching_frames": 0,
        "adding_audio": 0,
        "finding_file": 0,
        "response_prep": 0
    }

    # ── 1. TTS ──────────────────────────────────────────────────────────────
    start = time.time()
    temp_audio_path = os.path.join(TEMP_AUDIO_DIR, f"bench_{unique_id}_tts.wav")
    try:
        #response = openai_client.audio.speech.create(
        #    model="tts-1",
        #    voice=voice,
        #    input=text,
        #    response_format="wav"
        #)
        #response.stream_to_file(temp_audio_path)
        generate_sarvam_tts(text, temp_audio_path)
        normalize_audio(temp_audio_path)
        timings["tts"] = time.time() - start
        print(f"[BENCH {unique_id}] TTS completed in {timings['tts']:.3f}s")
    except Exception as e:
        timings["tts"] = time.time() - start
        print(f"[BENCH {unique_id}] TTS failed: {e}")
        raise HTTPException(500, f"TTS failed: {str(e)}")

    # ── 2. MuseTalk inference ───────────────────────────────────────────────
    start = time.time()
    result_dir = os.path.join(RESULT_BASE_DIR, unique_id)
    os.makedirs(result_dir, exist_ok=True)

    try:
        avatar.batch_size = batch_size
        avatar.inference(
            audio_path=temp_audio_path,
            out_vid_name=f"bench_{unique_id}",
            fps=25,
            skip_save_images=False,
            #batch_size=batch_size
        )
        timings["inference"] = time.time() - start
        print(f"[BENCH {unique_id}] Inference completed in {timings['inference']:.3f}s")
    except Exception as e:
        import traceback
        timings["inference"] = time.time() - start
        print(f"[BENCH {unique_id}] Inference failed: {e}")
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {str(e)}")

    # ── 3. FFmpeg stitching & audio add (manual measurement) ────────────────
    # MuseTalk does this internally — we approximate
    start = time.time()
    # ... no extra code needed, MuseTalk already timed it
    timings["stitching_frames_and_audio"] = time.time() - start  # small

    # ── 4. Find generated video ─────────────────────────────────────────────
    start = time.time()
    output_video = None
    vid_output_dir = avatar.video_out_path

    if os.path.exists(vid_output_dir):
        mp4_files = [f for f in os.listdir(vid_output_dir) if f.endswith(".mp4")]
        if mp4_files:
            mp4_files.sort(key=lambda f: os.path.getmtime(os.path.join(vid_output_dir, f)), reverse=True)
            output_video = os.path.join(vid_output_dir, mp4_files[0])
            print(f"[BENCH {unique_id}] Video found: {output_video}")

    timings["finding_file"] = time.time() - start

    if not output_video:
        raise HTTPException(500, "Video not generated")

    # ── Final timings & extra info ─────────────────────────────────────────
    timings["total"] = time.time() - start_total

    # Convert to ms
    timings_ms = {k: round(v * 1000, 1) for k, v in timings.items()}

    # Estimate frames (audio length / 0.04 s per frame at 25 fps)
    # For accurate frames, we'd need to count whisper_chunks — add later if needed
    estimated_frames = int((timings["inference"] * 25) + 0.5)  # rough estimate
    timings_ms["estimated_frames"] = estimated_frames
    timings_ms["estimated_duration_sec"] = round(estimated_frames / 25, 2)

    print(f"[BENCH {unique_id}] SUMMARY")
    print(f"  TTS:                {timings_ms['tts']} ms")
    print(f"  Inference:          {timings_ms['inference']} ms")
    print(f"  Stitching + audio:  {timings_ms['stitching_frames_and_audio']} ms")
    print(f"  Find file:          {timings_ms['finding_file']} ms")
    print(f"  Total turn:         {timings_ms['total']} ms")
    print(f"  Estimated frames:   {estimated_frames}")
    print(f"  Est. duration:      {timings_ms['estimated_duration_sec']} seconds")

    return FileResponse(
        path=output_video,
        media_type="video/mp4",
        filename=f"bench_{unique_id}.mp4",
        headers={
            "X-Benchmark-Timings": json.dumps(timings_ms),
            "X-Unique-ID": unique_id
        }
    )
from fastapi import WebSocket, WebSocketDisconnect
import json

from fastapi import WebSocket, WebSocketDisconnect
import json
import asyncio
import os
import uuid
from fastapi import HTTPException
from pathlib import Path

# Assuming GENERATED_VIDEOS_DIR is already defined earlier in your file
GENERATED_VIDEOS_DIR = "results/v15/avatars/short_bengal/vid_output"

@app.websocket("/ws-avatar")
async def ws_avatar(websocket: WebSocket):
    await websocket.accept()
    print("[WS 7007] New client connected")

    try:
        while True:
            data = await websocket.receive_json()
            text = data.get("text")
            if not text:
                await websocket.send_json({"status": "error", "message": "No text provided"})
                continue

            unique_id = uuid.uuid4().hex[:12]
            print(f"[WS 7007] Received text: {text}")

            await websocket.send_json({"status": "processing", "text": text[:100]})

            # Step 1: Text → TTS (OpenAI)
            temp_audio_path = os.path.join(TEMP_AUDIO_DIR, f"{unique_id}_tts.wav")
            try:
                #response = openai_client.audio.speech.create(
                #    model="tts-1",
                #    voice="nova",  # female voice - change if needed
                #    input=text,
                #    response_format="wav"
                #)
                #response.stream_to_file(temp_audio_path)
                generate_sarvam_tts(text, temp_audio_path)
                normalize_audio(temp_audio_path)
                print(f"[WS 7007] TTS audio saved: {temp_audio_path}")
            except Exception as e:
                print(f"[WS 7007] TTS error: {e}")
                await websocket.send_json({"status": "error", "message": f"TTS failed: {str(e)}"})
                continue

            # Step 2: Audio → MuseTalk inference
            try:
                avatar.inference(
                    audio_path=temp_audio_path,
                    out_vid_name=f"ws_{unique_id}",
                    fps=25,
                    skip_save_images=False  # False to save video; set True later for speed
                )
                print(f"[WS 7007] Inference completed")
            except Exception as e:
                print(f"[WS 7007] Inference error: {e}")
                await websocket.send_json({"status": "error", "message": f"Inference failed: {str(e)}"})
                continue

            # Step 3: Build and send correct video URL
            video_filename = f"ws_{unique_id}.mp4"
            video_url = f"/videos/{video_filename}"

            # Optional: Clean up temp audio (uncomment if you don't need it)
            # try:
            #     os.remove(temp_audio_path)
            # except:
            #     pass

            await websocket.send_json({
                "status": "ready",
                "video": video_url
            })
            print(f"[WS 7007] Sent ready with video URL: {video_url}")

    except WebSocketDisconnect:
        print("[WS 7007] Client disconnected")
    except Exception as e:
        print(f"[WS 7007] General error: {e}")
        await websocket.send_json({"status": "error", "message": str(e)})
    finally:
        await websocket.close()
from fastapi.responses import FileResponse
from pathlib import Path

@app.get("/videos/{filename}")
async def get_video(filename: str):
    video_path = Path("results/v15/avatars/short_bengal/vid_output") / filename
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=filename,
        headers={"Cache-Control": "no-cache"}  # prevent old video caching
    )


@app.get("/health")
async def health():
    return {"status": "ok", "avatar": AVATAR_KEY, "models_loaded": True}

def run_local_audio_test():
    import time

    # 👉 Give your audio file path here
    audio_path = "/home/aionos/eega/musetalk-avatar/avatar-conversational/sample.wav"   # <-- CHANGE THIS

    unique_id = "sample"

    print("\n=== RUNNING LOCAL AUDIO TEST ===")

    # Step 0: Check audio exists
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    print(f"Using audio: {audio_path}")

    # Step 1: Avatar inference directly
    print("Running MuseTalk inference...")
    start = time.time()

    avatar.inference(
        audio_path=audio_path,
        out_vid_name=f"avatar_{unique_id}",
        fps=25,
        skip_save_images=False   # set True later for speed
    )

    print(f"Inference done in {time.time() - start:.2f}s")

    # Step 2: Find output video
    vid_output_dir = avatar.video_out_path

    mp4_files = [f for f in os.listdir(vid_output_dir) if f.endswith(".mp4")]
    if not mp4_files:
        raise RuntimeError("No video generated!")

    mp4_files.sort(
        key=lambda f: os.path.getmtime(os.path.join(vid_output_dir, f)),
        reverse=True
    )

    output_video = os.path.join(vid_output_dir, mp4_files[0])

    print("\n✅ DONE!")
    print(f"📁 Video saved at: {output_video}")

    # Optional: VRAM stats
    try:
        import torch
        print(f"🔥 VRAM allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"🔥 VRAM reserved:  {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
    except:
        pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7007, reload=False)
    #run_local_audio_test()
