import argparse
import os
from omegaconf import OmegaConf
import numpy as np
import cv2
import torch
import glob
import pickle
import sys
from tqdm import tqdm
import copy
import json
from transformers import WhisperModel
from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.utils import datagen
from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs
from musetalk.utils.blending import get_image_prepare_material, get_image_blending
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor
import shutil
import threading
import queue
import time
import subprocess

# Global model variables (loaded once)
vae = None
unet = None
pe = None
whisper = None
audio_processor = None
fp = None
device = None
timesteps = None

def load_models(
    gpu_id=0,
    version="v15",
    whisper_dir="./models/whisper",
    vae_type="sd-vae",
    unet_config="./models/musetalkV15/musetalk.json",
    unet_model_path="./models/musetalkV15/unet.pth",
    left_cheek_width=90,
    right_cheek_width=90
):
    global vae, unet, pe, whisper, audio_processor, fp, device, timesteps

    if vae is not None:
        print("Models already loaded — skipping reload")
        return

    print("=== Loading MuseTalk models ===")

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    vae, unet, pe = load_all_model(
        unet_model_path=unet_model_path,
        vae_type=vae_type,
        unet_config=unet_config,
        device=device
    )

    timesteps = torch.tensor([0], device=device)

    pe = pe.half().to(device)
    vae.vae = vae.vae.half().to(device)
    unet.model = unet.model.half().to(device)

    audio_processor = AudioProcessor(feature_extractor_path=whisper_dir)

    whisper = WhisperModel.from_pretrained(whisper_dir)
    whisper = whisper.to(device=device, dtype=unet.model.dtype).eval()
    whisper.requires_grad_(False)

    # FaceParsing initialization
    if version == "v15":
        fp = FaceParsing(
            left_cheek_width=left_cheek_width,
            right_cheek_width=right_cheek_width
        )
    else:
        fp = FaceParsing()

    print("=== All models loaded successfully ===")


def fast_check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except:
        return False


def video2imgs(vid_path, save_path, ext='.png', cut_frame=10000000):
    cap = cv2.VideoCapture(vid_path)
    count = 0
    while True:
        if count > cut_frame:
            break
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(f"{save_path}/{count:08d}.png", frame)
            count += 1
        else:
            break


def osmakedirs(path_list):
    for path in path_list:
        os.makedirs(path) if not os.path.exists(path) else None


@torch.no_grad()
class Avatar:
    def __init__(self, avatar_id, video_path, bbox_shift, batch_size, preparation, version="v15"):
        self.avatar_id = avatar_id
        self.video_path = video_path
        self.bbox_shift = bbox_shift
        self.version = version
        self.batch_size = batch_size
        self.preparation = preparation

        if self.version == "v15":
            self.base_path = f"./results/{self.version}/avatars/{avatar_id}"
        else:
            self.base_path = f"./results/avatars/{avatar_id}"

        self.avatar_path = self.base_path
        self.full_imgs_path = f"{self.avatar_path}/full_imgs"
        self.coords_path = f"{self.avatar_path}/coords.pkl"
        self.latents_out_path = f"{self.avatar_path}/latents.pt"
        self.video_out_path = f"{self.avatar_path}/vid_output/"
        self.mask_out_path = f"{self.avatar_path}/mask"
        self.mask_coords_path = f"{self.avatar_path}/mask_coords.pkl"
        self.avatar_info_path = f"{self.avatar_path}/avator_info.json"

        self.avatar_info = {
            "avatar_id": avatar_id,
            "video_path": video_path,
            "bbox_shift": bbox_shift,
            "version": version
        }

        self.idx = 0
        self.init()

    def init(self):
        if self.preparation:
            if os.path.exists(self.avatar_path):
                response = input(f"{self.avatar_id} exists, Do you want to re-create it ? (y/n)")
                if response.lower() == "y":
                    shutil.rmtree(self.avatar_path)
                    print("*********************************")
                    print(f" creating avator: {self.avatar_id}")
                    print("*********************************")
                    osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                    self.prepare_material()
                else:
                    self.load_cached_data()
            else:
                print("*********************************")
                print(f" creating avator: {self.avatar_id}")
                print("*********************************")
                osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                self.prepare_material()
        else:
            if not os.path.exists(self.avatar_path):
                print(f"{self.avatar_id} does not exist, you should set preparation to True")
                sys.exit()
            self.load_cached_data()

    def load_cached_data(self):
        self.input_latent_list_cycle = torch.load(self.latents_out_path)
        with open(self.coords_path, 'rb') as f:
            self.coord_list_cycle = pickle.load(f)
        input_img_list = glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
        input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        self.frame_list_cycle = read_imgs(input_img_list)
        with open(self.mask_coords_path, 'rb') as f:
            self.mask_coords_list_cycle = pickle.load(f)
        input_mask_list = glob.glob(os.path.join(self.mask_out_path, '*.[jpJP][pnPN]*[gG]'))
        input_mask_list = sorted(input_mask_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        self.mask_list_cycle = read_imgs(input_mask_list)

    def prepare_material(self):
        print("preparing data materials ... ...")
        with open(self.avatar_info_path, "w") as f:
            json.dump(self.avatar_info, f)

        if os.path.isfile(self.video_path):
            video2imgs(self.video_path, self.full_imgs_path, ext='png')
        else:
            print(f"copy files in {self.video_path}")
            files = os.listdir(self.video_path)
            files.sort()
            files = [file for file in files if file.split(".")[-1] == "png"]
            for filename in files:
                shutil.copyfile(f"{self.video_path}/{filename}", f"{self.full_imgs_path}/{filename}")

        input_img_list = sorted(glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]')))
        print("extracting landmarks...")
        coord_list, frame_list = get_landmark_and_bbox(input_img_list, self.bbox_shift)

        input_latent_list = []
        idx = -1
        coord_placeholder = (0.0, 0.0, 0.0, 0.0)
        for bbox, frame in zip(coord_list, frame_list):
            idx = idx + 1
            if bbox == coord_placeholder:
                continue
            x1, y1, x2, y2 = bbox
            if self.version == "v15":
                y2 = y2 + 10
                y2 = min(y2, frame.shape[0])
                coord_list[idx] = [x1, y1, x2, y2]
            crop_frame = frame[y1:y2, x1:x2]
            resized_crop_frame = cv2.resize(crop_frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents = vae.get_latents_for_unet(resized_crop_frame)
            input_latent_list.append(latents)

        self.frame_list_cycle = frame_list + frame_list[::-1]
        self.coord_list_cycle = coord_list + coord_list[::-1]
        self.input_latent_list_cycle = input_latent_list + input_latent_list[::-1]
        self.mask_coords_list_cycle = []
        self.mask_list_cycle = []

        for i, frame in enumerate(tqdm(self.frame_list_cycle)):
            cv2.imwrite(f"{self.full_imgs_path}/{str(i).zfill(8)}.png", frame)
            x1, y1, x2, y2 = self.coord_list_cycle[i]
            mask, crop_box = get_image_prepare_material(frame, [x1, y1, x2, y2], fp=fp, mode='jaw')
            cv2.imwrite(f"{self.mask_out_path}/{str(i).zfill(8)}.png", mask)
            self.mask_coords_list_cycle += [crop_box]
            self.mask_list_cycle.append(mask)

        with open(self.mask_coords_path, 'wb') as f:
            pickle.dump(self.mask_coords_list_cycle, f)
        with open(self.coords_path, 'wb') as f:
            pickle.dump(self.coord_list_cycle, f)
        torch.save(self.input_latent_list_cycle, os.path.join(self.latents_out_path))

    def process_frames(self, res_frame_queue, video_len, skip_save_images):
        print(video_len)
        while True:
            if self.idx >= video_len - 1:
                break
            try:
                start = time.time()
                res_frame = res_frame_queue.get(block=True, timeout=1)
            except queue.Empty:
                continue
            bbox = self.coord_list_cycle[self.idx % (len(self.coord_list_cycle))]
            ori_frame = self.frame_list_cycle[self.idx % (len(self.frame_list_cycle))].copy()
            x1, y1, x2, y2 = bbox
            try:
                res_frame = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
            except:
                continue
            mask = self.mask_list_cycle[self.idx % (len(self.mask_list_cycle))]
            mask_crop_box = self.mask_coords_list_cycle[self.idx % (len(self.mask_coords_list_cycle))]
            combine_frame = get_image_blending(ori_frame, res_frame, bbox, mask, mask_crop_box)
            if not skip_save_images:
                cv2.imwrite(f"{self.avatar_path}/tmp/{str(self.idx).zfill(8)}.png", combine_frame)
            self.idx = self.idx + 1

    @torch.no_grad()
    def inference(self, audio_path, out_vid_name, fps, skip_save_images):
        os.makedirs(self.avatar_path + '/tmp', exist_ok=True)
        print("start inference")

        start_time = time.time()
        whisper_input_features, librosa_length = audio_processor.get_audio_feature(
            audio_path, weight_dtype=unet.model.dtype
        )
        whisper_chunks = audio_processor.get_whisper_chunk(
            whisper_input_features,
            device,
            unet.model.dtype,
            whisper,
            librosa_length,
            fps=fps,
            audio_padding_length_left=2,
            audio_padding_length_right=2,
        )
        print(f"processing audio:{audio_path} costs {(time.time() - start_time) * 1000:.2f}ms")

        video_num = len(whisper_chunks)
        res_frame_queue = queue.Queue()
        self.idx = 0

        process_thread = threading.Thread(
            target=self.process_frames,
            args=(res_frame_queue, video_num, skip_save_images)
        )
        process_thread.start()

        gen = datagen(whisper_chunks, self.input_latent_list_cycle, self.batch_size)
        start_time = time.time()

        for i, (whisper_batch, latent_batch) in enumerate(
            tqdm(gen, total=int(np.ceil(float(video_num) / self.batch_size)))
        ):
            audio_feature_batch = pe(whisper_batch.to(device))
            latent_batch = latent_batch.to(device=device, dtype=unet.model.dtype)
            pred_latents = unet.model(
                latent_batch, timesteps, encoder_hidden_states=audio_feature_batch
            ).sample
            pred_latents = pred_latents.to(device=device, dtype=vae.vae.dtype)
            recon = vae.decode_latents(pred_latents)
            for res_frame in recon:
                res_frame_queue.put(res_frame)

        process_thread.join()

        generation_time = time.time() - start_time
        if skip_save_images:
            print(f'Total process time of {video_num} frames without saving images = {generation_time:.2f}s')
        else:
            print(f'Total process time of {video_num} frames including saving images = {generation_time:.2f}s')

        if out_vid_name is not None and not skip_save_images:
            cmd_img2video = (
                f"ffmpeg -y -v warning -r {fps} -f image2 "
                f"-i {self.avatar_path}/tmp/%08d.png "
                f"-vcodec libx264 -vf format=yuv420p -crf 18 "
                f"{self.avatar_path}/temp.mp4"
            )
            print("[DEBUG] Running:", cmd_img2video)
            subprocess.run(cmd_img2video, shell=True, check=True, capture_output=True, text=True)

            output_vid = os.path.join(self.video_out_path, f"{out_vid_name}.mp4")
            print(f"[DEBUG] Saving final video to: {output_vid}")

            cmd_combine_audio = (
                f"ffmpeg -y -v warning -i {audio_path} "
                f"-i {self.avatar_path}/temp.mp4 {output_vid}"
            )
            print("[DEBUG] Running:", cmd_combine_audio)
            subprocess.run(cmd_combine_audio, shell=True, check=True, capture_output=True, text=True)

            try:
                os.remove(f"{self.avatar_path}/temp.mp4")
                shutil.rmtree(f"{self.avatar_path}/tmp")
            except Exception as e:
                print(f"[WARNING] Cleanup failed: {e}")

            print(f"result is saved to {output_vid}")
        else:
            print("[INFO] Skipping video saving (skip_save_images=True or no out_vid_name)")

        print("\n")

    @torch.no_grad()
    def inference_stream_to_callback(
        self,
        audio_path,
        frame_callback,
        fps=25,
        batch_size=12,          # FIX #1: was 2 — increased to 12 for GPU efficiency
                                 # (2 caused ~16x more kernel launches, stuttering every 80ms)
        cancel_event=None        # FIX #2: NEW — threading.Event so caller can abort the thread
    ):
        """
        Streaming inference: generates frames as fast as GPU allows and
        immediately calls frame_callback(jpeg_bytes) for each frame.

        KEY DESIGN DECISIONS:
        - NO server-side time.sleep() pacing.  The old code slept between frames
          to pace delivery at 25 fps, but sleep() has ±5-15ms OS jitter which
          accumulates into audible lip-sync drift.  Instead we send frames as
          fast as the GPU produces them.  The client buffers frames and uses
          audio.currentTime as the master clock to pick the correct frame index.
        - frame_idx is a LOCAL variable (not self.idx) so multiple concurrent
          calls don't corrupt each other's cycle position.
        - cancel_event: caller sets this to abort mid-stream (e.g. client disconnect).
          Without this the thread kept running and holding the GPU after disconnect.

        CALLER MUST:
          cancel = threading.Event()
          t = threading.Thread(target=avatar.inference_stream_to_callback,
                               args=(audio_path, cb, 25, 12, cancel))
          t.start()
          # on disconnect: cancel.set()
        """
        print(f"[STREAM] Starting streaming inference | audio={audio_path} | fps={fps} | batch={batch_size}")
        stream_start = time.time()

        # ── 1. Audio → Whisper chunks ─────────────────────────────────────
        t0 = time.time()
        whisper_input_features, librosa_length = audio_processor.get_audio_feature(
            audio_path, weight_dtype=unet.model.dtype
        )
        whisper_chunks = audio_processor.get_whisper_chunk(
            whisper_input_features,
            device,
            unet.model.dtype,
            whisper,
            librosa_length,
            fps=fps,
            audio_padding_length_left=2,
            audio_padding_length_right=2,
        )
        total_frames = len(whisper_chunks)
        print(f"[STREAM] Audio processed in {(time.time()-t0)*1000:.1f}ms | total_frames={total_frames} "
              f"| estimated_duration={total_frames/fps:.2f}s")

        # ── 2. GPU generation loop ────────────────────────────────────────
        gen = datagen(whisper_chunks, self.input_latent_list_cycle, batch_size)
        frame_idx = 0          # LOCAL — not self.idx — safe for concurrent calls
        batch_num  = 0
        frames_sent = 0

        for whisper_batch, latent_batch in gen:

            # Check cancellation before every GPU batch
            # FIX #2: without this, disconnected clients kept the GPU busy
            if cancel_event is not None and cancel_event.is_set():
                print(f"[STREAM] Cancelled at frame {frame_idx} (client disconnected)")
                return

            batch_t0 = time.time()

            audio_feature_batch = pe(whisper_batch.to(device))
            latent_batch = latent_batch.to(device=device, dtype=unet.model.dtype)
            pred_latents = unet.model(
                latent_batch, timesteps, encoder_hidden_states=audio_feature_batch
            ).sample
            pred_latents = pred_latents.to(device=device, dtype=vae.vae.dtype)
            recon = vae.decode_latents(pred_latents)

            batch_gpu_ms = (time.time() - batch_t0) * 1000
            print(f"[STREAM] batch {batch_num} | GPU={batch_gpu_ms:.1f}ms | "
                  f"frames {frame_idx}–{frame_idx + len(recon) - 1} of {total_frames}")

            for res_frame in recon:

                # Check cancellation per-frame too (fine-grained abort)
                if cancel_event is not None and cancel_event.is_set():
                    print(f"[STREAM] Cancelled mid-batch at frame {frame_idx}")
                    return

                # ── Blend frame ───────────────────────────────────────
                blend_t0  = time.time()
                bbox      = self.coord_list_cycle[frame_idx % len(self.coord_list_cycle)]
                ori_frame = self.frame_list_cycle[frame_idx % len(self.frame_list_cycle)].copy()
                x1, y1, x2, y2 = bbox
                try:
                    res_frame_resized = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
                except Exception as e:
                    print(f"[STREAM] resize error at frame {frame_idx}: {e} — skipping")
                    frame_idx += 1
                    continue

                mask          = self.mask_list_cycle[frame_idx % len(self.mask_list_cycle)]
                mask_crop_box = self.mask_coords_list_cycle[frame_idx % len(self.mask_coords_list_cycle)]
                combine_frame = get_image_blending(ori_frame, res_frame_resized, bbox, mask, mask_crop_box)
                blend_ms = (time.time() - blend_t0) * 1000

                # Log blend time for first frame of each batch to track performance
                if frames_sent == 0 or frame_idx % batch_size == 0:
                    print(f"[STREAM] frame {frame_idx} blend+encode={blend_ms:.1f}ms")

                # ── Encode to JPEG ─────────────────────────────────────
                ok, jpeg_buf = cv2.imencode('.jpg', combine_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    # FIX #3: NO time.sleep() here.
                    # Old code slept until (send_start + frame_idx/fps) to pace delivery.
                    # Problem: sleep() has ±5-15ms OS jitter → accumulates to 100ms+ drift
                    # over a 3-second sentence. Also left GPU idle during sleep.
                    # Solution: send immediately. Client uses audio.currentTime as master
                    # clock and picks the correct frame index — jitter-free.
                    frame_callback(jpeg_buf.tobytes())
                    frames_sent += 1

                    # Log every 10 frames so you can see streaming is live in server logs
                    if frames_sent % 10 == 0:
                        elapsed = time.time() - stream_start
                        print(f"[STREAM] ... {frames_sent}/{total_frames} frames sent "
                              f"| elapsed={elapsed:.2f}s "
                              f"| audio_equiv={frame_idx/fps:.2f}s")

                frame_idx += 1
            batch_num += 1

        total_time = time.time() - stream_start
        print(f"[STREAM] Done — {frames_sent} frames sent in {total_time:.2f}s "
              f"| realtime_factor={total_frames/fps/total_time:.2f}x "
              f"| avg_fps={frames_sent/total_time:.1f}")


# ====================== FOR PERSISTENT API ======================
_global_avatar_cache = {}

def get_avatar(avatar_id: str, inference_config_path: str = None):
    global _global_avatar_cache

    if avatar_id in _global_avatar_cache:
        return _global_avatar_cache[avatar_id]

    print(f"[Persistent] Creating new Avatar instance: {avatar_id}")

    if inference_config_path:
        config = OmegaConf.load(inference_config_path)
    else:
        config = OmegaConf.load("short_bengal.yaml")

    avatar_cfg = config[avatar_id]
    avatar_cfg["preparation"] = False

    avatar = Avatar(
        avatar_id=avatar_id,
        video_path=avatar_cfg["video_path"],
        bbox_shift=avatar_cfg.get("bbox_shift", 0),
        batch_size=32,
        preparation=bool(avatar_cfg.get("preparation", False)),
        version="v15"
    )

    _global_avatar_cache[avatar_id] = avatar
    print(f"[Persistent] Avatar {avatar_id} ready")
    return avatar


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, default="v15", choices=["v1", "v15"])
    parser.add_argument("--ffmpeg_path", type=str, default="./ffmpeg-4.4-amd64-static/")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--vae_type", type=str, default="sd-vae")
    parser.add_argument("--unet_config", type=str, default="./models/musetalkV15/musetalk.json")
    parser.add_argument("--unet_model_path", type=str, default="./models/musetalkV15/unet.pth")
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper")
    parser.add_argument("--inference_config", type=str, default="configs/inference/realtime.yaml")
    parser.add_argument("--bbox_shift", type=int, default=0)
    parser.add_argument("--result_dir", default='./results')
    parser.add_argument("--extra_margin", type=int, default=10)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--audio_padding_length_left", type=int, default=2)
    parser.add_argument("--audio_padding_length_right", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--output_vid_name", type=str, default=None)
    parser.add_argument("--use_saved_coord", action="store_true")
    parser.add_argument("--saved_coord", action="store_true")
    parser.add_argument("--parsing_mode", default='jaw')
    parser.add_argument("--left_cheek_width", type=int, default=90)
    parser.add_argument("--right_cheek_width", type=int, default=90)
    parser.add_argument("--skip_save_images", action="store_true")

    args = parser.parse_args()

    load_models(
        gpu_id=args.gpu_id,
        version=args.version,
        whisper_dir=args.whisper_dir,
        vae_type=args.vae_type,
        unet_config=args.unet_config,
        unet_model_path=args.unet_model_path,
        left_cheek_width=args.left_cheek_width,
        right_cheek_width=args.right_cheek_width
    )

    if not fast_check_ffmpeg():
        print("Adding ffmpeg to PATH")
        path_separator = ';' if sys.platform == 'win32' else ':'
        os.environ["PATH"] = f"{args.ffmpeg_path}{path_separator}{os.environ['PATH']}"
        if not fast_check_ffmpeg():
            print("Warning: ffmpeg not found")

    inference_config = OmegaConf.load(args.inference_config)
    print(inference_config)

    for avatar_id in inference_config:
        avatar_cfg = inference_config[avatar_id]
        data_preparation = avatar_cfg["preparation"]
        video_path = avatar_cfg["video_path"]

        version = avatar_cfg.get("version", "v15")
        bbox_shift = avatar_cfg.get("bbox_shift", 0 if version == "v15" else None)

        avatar = Avatar(
            avatar_id=avatar_id,
            video_path=video_path,
            bbox_shift=bbox_shift,
            batch_size=args.batch_size,
            preparation=data_preparation,
            version=version
        )

        audio_clips = avatar_cfg["audio_clips"]
        for audio_num, audio_path in audio_clips.items():
            print("Inferring using:", audio_path)
            avatar.inference(
                audio_path=audio_path,
                out_vid_name=audio_num,
                fps=args.fps,
                skip_save_images=args.skip_save_images
            )