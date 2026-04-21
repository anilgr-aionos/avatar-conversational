import os
import json           # FIX #1: was missing — caused NameError in /benchmark-avatar endpoint
import subprocess
import shutil
import uuid
import tempfile
import threading
import re as _re
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import traceback
from fastapi import Body
import requests

app = FastAPI(title="MuseTalk Persistent Avatar API")

import os
from fastapi import WebSocket, WebSocketDisconnect
import cv2
import base64
import asyncio
from dotenv import load_dotenv
from fastapi.staticfiles import StaticFiles

# Mount static folder so /static/index.html is accessible
app.mount("/static", StaticFiles(directory="static"), name="static")
load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

# ==================== CONFIG ====================
CONFIG_YAML     = "short_bengal.yaml"
AVATAR_KEY      = "short_bengal"
RESULT_BASE_DIR = "results/api_persistent"
TEMP_AUDIO_DIR  = "/tmp/musetalk_persistent"

os.makedirs(RESULT_BASE_DIR, exist_ok=True)
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

# ==================== IMPORT MUSE ====================
import scripts.realtime_inference as muse

# ==================== STARTUP: LOAD EVERYTHING ONCE ====================
print("=== Loading MuseTalk models ONCE at startup ===")
muse.load_models(
    gpu_id=0,
    version="v15",
    left_cheek_width=90,
    right_cheek_width=90
)
print("=== Models loaded successfully ===")

avatar = muse.get_avatar(AVATAR_KEY, CONFIG_YAML)
print(f"=== Avatar '{AVATAR_KEY}' ready ===")
print("=== MuseTalk Persistent Server Ready ===")

# ==================== TTS SARVAM ====================
def generate_sarvam_tts(text: str, output_path: str, voice="en-IN"):
    headers = {
        "Authorization": f"Bearer {SARVAM_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "text": text,
        "voice": voice,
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


# ==================== VIDEO ENDPOINTS ====================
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


@app.get("/videos/{filename}")
async def get_video(filename: str):
    from pathlib import Path
    video_path = Path("results/v15/avatars/short_bengal/vid_output") / filename
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=filename,
        headers={"Cache-Control": "no-cache"}
    )


# ==================== TTS AUDIO SERVING ====================
@app.get("/tts-audio/{filename}")
async def serve_tts_audio(filename: str):
    """Serve TTS WAV files so the browser can play audio in sync with streamed frames."""
    safe = _re.sub(r'[^a-zA-Z0-9_.\-]', '', filename)
    audio_path = os.path.join(TEMP_AUDIO_DIR, safe)
    if not os.path.exists(audio_path):
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(
        path=audio_path,
        media_type="audio/wav",
        headers={"Cache-Control": "no-cache"}
    )


# ==================== /audio-avatar ====================
@app.post("/audio-avatar")
async def audio_to_avatar(audio: UploadFile = File(...)):
    unique_id = uuid.uuid4().hex[:12]

    import re
    original_name = audio.filename
    safe_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', original_name)
    safe_name = safe_name[:100]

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
            skip_save_images=False
        )
        print(f"[REQUEST {unique_id}] Inference completed")
    except Exception as e:
        print(f"[REQUEST {unique_id}] Inference crashed:")
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {str(e)}")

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

    if not output_video:
        raise HTTPException(500, "Video not generated")

    return FileResponse(
        path=output_video,
        media_type="video/mp4",
        filename=f"avatar_{unique_id}.mp4"
    )


# ==================== /text-avatar ====================
@app.post("/text-avatar")
async def text_to_avatar(payload: dict = Body(...)):
    unique_id = uuid.uuid4().hex[:12]
    text = payload.get("text")
    voice = payload.get("voice", "nova")

    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if not text.strip():
        raise HTTPException(status_code=400, detail="text cannot be empty")

    print(f"[TEXT-AVATAR {unique_id}] Text received (len={len(text)}): {text[:80]}...")

    temp_audio_path = os.path.join(TEMP_AUDIO_DIR, f"{unique_id}_tts.wav")

    try:
        print(f"[TEXT-AVATAR {unique_id}] Calling Sarvam TTS...")
        generate_sarvam_tts(text, temp_audio_path)
        normalize_audio(temp_audio_path)
        print(f"[TEXT-AVATAR {unique_id}] TTS audio saved: {temp_audio_path}")
    except Exception as e:
        print(f"[TEXT-AVATAR {unique_id}] TTS failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")

    result_dir = os.path.join(RESULT_BASE_DIR, unique_id)
    os.makedirs(result_dir, exist_ok=True)

    try:
        print(f"[TEXT-AVATAR {unique_id}] Starting MuseTalk inference...")
        avatar.inference(
            audio_path=temp_audio_path,
            out_vid_name=f"avatar_{unique_id}",
            fps=25,
            skip_save_images=False
        )
        print(f"[TEXT-AVATAR {unique_id}] Inference completed")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Avatar generation failed: {str(e)}")

    output_video = None
    vid_output_dir = avatar.video_out_path

    if os.path.exists(vid_output_dir):
        mp4_files = [f for f in os.listdir(vid_output_dir) if f.endswith(".mp4")]
        if mp4_files:
            mp4_files.sort(key=lambda f: os.path.getmtime(os.path.join(vid_output_dir, f)), reverse=True)
            output_video = os.path.join(vid_output_dir, mp4_files[0])
            print(f"[TEXT-AVATAR {unique_id}] Returning video: {output_video}")

    if not output_video or not os.path.exists(output_video):
        raise HTTPException(status_code=500, detail="Avatar video not generated")

    return FileResponse(
        path=output_video,
        media_type="video/mp4",
        filename=f"avatar_{unique_id}.mp4"
    )


# ==================== /benchmark-avatar ====================
import time

@app.post("/benchmark-avatar")
async def benchmark_avatar(payload: dict = Body(...)):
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
        "stitching_frames_and_audio": 0,
        "finding_file": 0,
    }

    # ── TTS ──────────────────────────────────────────────────────────────
    start = time.time()
    temp_audio_path = os.path.join(TEMP_AUDIO_DIR, f"bench_{unique_id}_tts.wav")
    try:
        generate_sarvam_tts(text, temp_audio_path)
        normalize_audio(temp_audio_path)
        timings["tts"] = time.time() - start
        print(f"[BENCH {unique_id}] TTS completed in {timings['tts']:.3f}s")
    except Exception as e:
        timings["tts"] = time.time() - start
        raise HTTPException(500, f"TTS failed: {str(e)}")

    # ── MuseTalk inference ─────────────────────────────────────────────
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
        )
        timings["inference"] = time.time() - start
        print(f"[BENCH {unique_id}] Inference completed in {timings['inference']:.3f}s")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {str(e)}")

    # ── Find generated video ──────────────────────────────────────────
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

    timings["total"] = time.time() - start_total

    # FIX #1: json was not imported — this line crashed before
    timings_ms = {k: round(v * 1000, 1) for k, v in timings.items()}
    estimated_frames = int(timings["inference"] * 25 + 0.5)
    timings_ms["estimated_frames"] = estimated_frames
    timings_ms["estimated_duration_sec"] = round(estimated_frames / 25, 2)

    print(f"[BENCH {unique_id}] SUMMARY")
    for k, v in timings_ms.items():
        print(f"  {k}: {v}")

    return FileResponse(
        path=output_video,
        media_type="video/mp4",
        filename=f"bench_{unique_id}.mp4",
        headers={
            "X-Benchmark-Timings": json.dumps(timings_ms),
            "X-Unique-ID": unique_id
        }
    )


# ==================== /ws-avatar (simple non-streaming) ====================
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

            temp_audio_path = os.path.join(TEMP_AUDIO_DIR, f"{unique_id}_tts.wav")
            try:
                generate_sarvam_tts(text, temp_audio_path)
                normalize_audio(temp_audio_path)
                print(f"[WS 7007] TTS audio saved: {temp_audio_path}")
            except Exception as e:
                print(f"[WS 7007] TTS error: {e}")
                await websocket.send_json({"status": "error", "message": f"TTS failed: {str(e)}"})
                continue

            try:
                avatar.inference(
                    audio_path=temp_audio_path,
                    out_vid_name=f"ws_{unique_id}",
                    fps=25,
                    skip_save_images=False
                )
                print(f"[WS 7007] Inference completed")
            except Exception as e:
                print(f"[WS 7007] Inference error: {e}")
                await websocket.send_json({"status": "error", "message": f"Inference failed: {str(e)}"})
                continue

            video_filename = f"ws_{unique_id}.mp4"
            video_url = f"/videos/{video_filename}"

            await websocket.send_json({"status": "ready", "video": video_url})
            print(f"[WS 7007] Sent ready with video URL: {video_url}")

    except WebSocketDisconnect:
        print("[WS 7007] Client disconnected")
    except Exception as e:
        print(f"[WS 7007] General error: {e}")
        await websocket.send_json({"status": "error", "message": str(e)})
    finally:
        await websocket.close()


# ==================== /ws-stream-avatar (TRUE STREAMING) ====================
def _split_sentences(text: str):
    """Split text on sentence boundaries for per-sentence TTS+streaming chunks."""
    parts = _re.split(r'(?<=[.!?।])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]


@app.websocket("/ws-stream-avatar")
async def ws_stream_avatar(websocket: WebSocket):
    """
    Streaming avatar WebSocket.

    Server → Client protocol:
      {"status": "processing"}
      {"status": "sentence_start", "idx": N, "total": T, "audio_url": "...", "fps": 25}
      <binary JPEG frames — sent as fast as GPU produces them, NO server-side sleep>
      {"status": "sentence_end", "idx": N, "frames_sent": K}
      ... repeat for each sentence ...
      {"status": "stream_end"}

    Client → Server:
      {"text": "Hello world."}

    Key changes vs old version:
    - cancel_event (threading.Event) added so inference thread stops immediately
      when the client disconnects. Old code leaked GPU threads on disconnect.
    - frames sent immediately (no sleep). Client uses audio.currentTime as master
      clock. See index.html renderLoop().
    - batch_size=12 (was 2). 2 caused 16x more GPU kernel launches → micro-stutters.
    """
    await websocket.accept()
    loop = asyncio.get_event_loop()
    print("[WS-STREAM] Client connected")

    # FIX #2: one cancel_event per connection — set on disconnect to kill inference thread
    cancel_event = threading.Event()

    try:
        while True:
            data = await websocket.receive_json()
            text = data.get("text", "").strip()
            if not text:
                await websocket.send_json({"status": "error", "message": "No text provided"})
                continue

            unique_id = uuid.uuid4().hex[:12]
            print(f"[WS-STREAM {unique_id}] text='{text[:80]}'")
            await websocket.send_json({"status": "processing"})

            sentences = _split_sentences(text)
            total_sentences = len(sentences)
            print(f"[WS-STREAM {unique_id}] Split into {total_sentences} sentence(s): {sentences}")

            for s_idx, sentence in enumerate(sentences):

                # ── TTS for this sentence ──────────────────────────────────
                audio_filename = f"stream_{unique_id}_{s_idx}.wav"
                temp_audio_path = os.path.join(TEMP_AUDIO_DIR, audio_filename)

                print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: TTS start — '{sentence[:60]}'")
                tts_t0 = time.time()

                try:
                    generate_sarvam_tts(sentence, temp_audio_path)
                    normalize_audio(temp_audio_path)
                    print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: TTS done in "
                          f"{(time.time()-tts_t0)*1000:.0f}ms → {temp_audio_path}")
                except Exception as e:
                    print(f"[WS-STREAM {unique_id}] TTS error sentence {s_idx}: {e}")
                    await websocket.send_json({"status": "error", "message": f"TTS failed: {e}"})
                    break

                # STREAM_FPS: set to match actual GPU+blend delivery rate (~7 fps).
                # At fps=25 we generate 25 frames/s of audio but deliver at 7fps →
                # video always lags audio by 4x. At fps=8 we generate 8 frames/s of
                # audio and deliver at ~7fps → near real-time, both stay in sync.
                STREAM_FPS = 8

                audio_url = f"/tts-audio/{audio_filename}"
                await websocket.send_json({
                    "status": "sentence_start",
                    "idx": s_idx,
                    "total": total_sentences,
                    "audio_url": audio_url,
                    "fps": STREAM_FPS,
                })
                print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: sent sentence_start, "
                      f"audio_url={audio_url}")

                # ── Stream frames for this sentence ────────────────────────
                # FIX #2: pass cancel_event so thread exits cleanly on disconnect
                frame_queue = asyncio.Queue()

                def make_callback(q, lp):
                    def _cb(jpeg_bytes):
                        # thread-safe push from inference thread into asyncio event loop
                        lp.call_soon_threadsafe(q.put_nowait, jpeg_bytes)
                    return _cb

                frame_cb = make_callback(frame_queue, loop)
                cancel_event.clear()   # reset for this sentence

                def run_inference(ap, cb, ce):
                    try:
                        avatar.inference_stream_to_callback(
                            ap, cb, fps=STREAM_FPS, batch_size=12, cancel_event=ce
                        )
                    except Exception as exc:
                        print(f"[WS-STREAM {unique_id}] inference thread error: {exc}")
                        traceback.print_exc()
                    finally:
                        # Sentinel: tells the asyncio consumer loop that this sentence is done
                        loop.call_soon_threadsafe(frame_queue.put_nowait, None)
                        print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: inference thread finished — sentinel sent")

                infer_thread = threading.Thread(
                    target=run_inference,
                    args=(temp_audio_path, frame_cb, cancel_event),
                    daemon=True
                )
                infer_thread.start()
                print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: inference thread started")

                # Drain frames from queue and forward over WebSocket
                frames_sent = 0
                while True:
                    item = await frame_queue.get()
                    if item is None:
                        # sentinel — inference thread finished this sentence
                        print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: all frames received from inference thread")
                        break
                    await websocket.send_bytes(item)
                    frames_sent += 1
                    if frames_sent % 5 == 0:
                        print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: forwarded {frames_sent} frames → client")

                infer_thread.join(timeout=10.0)
                if infer_thread.is_alive():
                    print(f"[WS-STREAM {unique_id}] WARNING: inference thread still alive after join timeout")

                await websocket.send_json({
                    "status": "sentence_end",
                    "idx": s_idx,
                    "frames_sent": frames_sent,
                })
                print(f"[WS-STREAM {unique_id}] Sentence {s_idx}: done — {frames_sent} frames sent")

            await websocket.send_json({"status": "stream_end"})
            print(f"[WS-STREAM {unique_id}] All sentences done — stream_end sent")

    except WebSocketDisconnect:
        # FIX #2: tell the inference thread to stop immediately
        cancel_event.set()
        print("[WS-STREAM] Client disconnected — cancel_event set, inference thread will exit")
    except Exception as e:
        cancel_event.set()
        print(f"[WS-STREAM] Error: {e}")
        traceback.print_exc()
        try:
            await websocket.send_json({"status": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        print("[WS-STREAM] Connection closed")


# ==================== HEALTH ====================
@app.get("/health")
async def health():
    return {"status": "ok", "avatar": AVATAR_KEY, "models_loaded": True}


# ==================== MAIN ====================
if __name__ == "__main__":
    import uvicorn
    # ws_ping_interval=None disables keepalive pings that cause AssertionError
    # when large binary frame payloads are being streamed concurrently.
    uvicorn.run(app, host="0.0.0.0", port=7007, reload=False, ws_ping_interval=None)