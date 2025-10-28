import os
import subprocess
import shutil
import torch
import torchaudio
from yt_dlp import YoutubeDL
from transformers import AutoModel
from huggingface_hub import login
from tqdm import tqdm
import warnings
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore", message="FP16 is not supported on CPU; using FP32 instead")

# -------------------------
# Step 1: Hugging Face login
# -------------------------
HF_TOKEN = os.getenv("HF_TOKEN")  # Load from environment variable for safety
if not HF_TOKEN:
    raise ValueError("⚠ Please set your Hugging Face token in environment variable 'HF_TOKEN'")
login(HF_TOKEN)

# -------------------------
# Step 2: Load ASR model
# -------------------------
model_name = "ai4bharat/indic-conformer-600m-multilingual"
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")
model = model.to(device)

# -------------------------
# Step 3: Folders
# -------------------------
downloads_folder = "downloads"
transcriptions_folder = "transcriptions"
processed_folder = "processed"
os.makedirs(downloads_folder, exist_ok=True)
os.makedirs(transcriptions_folder, exist_ok=True)
os.makedirs(processed_folder, exist_ok=True)

# -------------------------
# Step 4: Parameters
# -------------------------
chunk_duration_sec = 30
target_sr = 16000
max_workers = 4  # Multi-threaded transcription

# -------------------------
# Step 5: Download YouTube video (MP4 only)
# -------------------------
def download_youtube_video(url, output_path=downloads_folder):
    os.makedirs(output_path, exist_ok=True)
    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4",
        "outtmpl": f"{output_path}/%(title)s.%(ext)s",
        "merge_output_format": "mp4",
        "quiet": False
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_title = ydl.prepare_filename(info)
        video_path = os.path.splitext(video_title)[0] + ".mp4"
    print(f"✅ Downloaded video: {video_path}")
    return video_path

# -------------------------
# Step 6: Extract audio
# -------------------------
def extract_audio_ffmpeg(video_path):
    audio_path = video_path.replace(".mp4", ".wav")
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "44100", "-ac", "2",
        audio_path, "-y"
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"🎧 Audio extracted: {audio_path}")
    os.remove(video_path)
    print(f"🗑 Deleted video: {video_path}")
    return audio_path

# -------------------------
# Step 7: Clean filename
# -------------------------
def clean_filename(filename):
    new_name = filename.replace("｜｜", "-").replace("｜", "-")
    new_name = re.sub(r'[\u0900-\u097F]+', '', new_name)
    parts = new_name.split("-")
    seen, unique_parts = set(), []
    for part in parts:
        part_clean = part.strip()
        if part_clean and part_clean.lower() not in seen:
            unique_parts.append(part_clean)
            seen.add(part_clean.lower())
    new_name = "-".join(unique_parts)
    new_name = new_name.replace(" ", "_")
    new_name = re.sub(r"[^\w\-\._]", "", new_name)
    return new_name

# -------------------------
# Step 8: Transcribe audio
# -------------------------
def transcribe_audio(audio_path):
    print(f"🚀 Using device: {device}")
    wav, sr = torchaudio.load(audio_path)
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(wav)
    wav = wav.to(device)

    num_samples_per_chunk = chunk_duration_sec * target_sr
    chunks = [wav[:, i:i+num_samples_per_chunk] for i in range(0, wav.shape[1], num_samples_per_chunk)]

    transcription_chunks = [None] * len(chunks)

    def transcribe_chunk(i, chunk):
        text = model(chunk, "hi", "rnnt")
        return i, text

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(transcribe_chunk, i, c): i for i, c in enumerate(chunks)}
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"Transcribing {os.path.basename(audio_path)}", unit="chunk", leave=False):
            i, text = f.result()
            transcription_chunks[i] = text

    final_text = " ".join(transcription_chunks)
    base_name = clean_filename(os.path.splitext(os.path.basename(audio_path))[0]) + "_transcription.txt"
    with open(os.path.join(transcriptions_folder, base_name), "w", encoding="utf-8") as f:
        f.write(final_text)

    shutil.move(audio_path, os.path.join(processed_folder, os.path.basename(audio_path)))
    print(f"✅ Transcription done & moved: {audio_path}")

# -------------------------
# Step 9: Main Workflow
# -------------------------
if __name__ == "__main__":
    urls_file = "urls.txt"
    if not os.path.exists(urls_file):
        print(f"⚠ {urls_file} not found! Create a file with YouTube URLs.")
        exit()

    with open(urls_file) as f:
        urls = [u.strip() for u in f if u.strip()]

    with tqdm(urls, desc="Processing YouTube URLs", unit="video") as url_bar:
        for url in url_bar:
            try:
                url_bar.set_postfix_str(url[:50] + ("..." if len(url) > 50 else ""))
                video = download_youtube_video(url)
                audio = extract_audio_ffmpeg(video)
                transcribe_audio(audio)

                urls.remove(url)
                with open(urls_file, "w") as f:
                    f.write("\n".join(urls) + "\n")
            except Exception as e:
                print(f"❌ Failed for {url}: {e}")
