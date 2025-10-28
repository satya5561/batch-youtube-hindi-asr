# 🎙️ Batch YouTube Hindi ASR (Speech-to-Text)

This project automates **YouTube Hindi speech transcription** using the **AI4Bharat Indic-Conformer-600M** model.  
It downloads YouTube videos, extracts audio, transcribes them to text in Hindi, and saves results — all in batch mode.

---

## 🚀 Features

- 🎥 Downloads **YouTube videos (MP4 only)**
- 🎧 Extracts **audio** via FFmpeg
- 🗣️ Transcribes **Hindi speech to text** using AI4Bharat's model
- ⚡ Multi-threaded processing for faster transcription
- 🧹 Automatically cleans filenames and organizes folders
- ✅ Removes processed URLs automatically

---

## 🧩 Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/batch-youtube-hindi-asr.git
cd batch-youtube-hindi-asr
```

### 2️⃣ Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3️⃣ Install Requirements
```bash
pip install -r requirements.txt
```

### 4️⃣ Install FFmpeg
Make sure FFmpeg is installed and available in your system PATH:
```bash
ffmpeg -version
```

---

## 🔑 Authentication

Export your Hugging Face token (replace with your own):
```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
# Windows (PowerShell)
setx HF_TOKEN "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

---

## ▶️ Usage

1. Create a `urls.txt` file with one YouTube link per line:
   ```
   https://www.youtube.com/watch?v=abcd1234
   https://www.youtube.com/watch?v=wxyz5678
   ```

2. Run the script:
   ```bash
   python batch_youtube_hindi_asr_mp4_only.py
   ```

3. Output folders:
   - 🎬 `downloads/` → temporary videos
   - 🎧 `processed/` → completed audios
   - 📝 `transcriptions/` → final text transcriptions

---

## 🧠 Model Used

- **Model:** [`ai4bharat/indic-conformer-600m-multilingual`](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
- **Framework:** PyTorch
- **Language:** Hindi (hi)

---

## ⚙️ Parameters

| Parameter | Default | Description |
|------------|----------|-------------|
| `chunk_duration_sec` | 30 | Audio chunk size (seconds) |
| `target_sr` | 16000 | Resample rate for audio |
| `max_workers` | 4 | Threads for parallel transcription |

---

## 🤝 Contributing

Contributions are welcome!  
Feel free to submit a pull request for:
- Adding language support  
- Improving transcription speed  
- Better text post-processing  

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 🌟 Acknowledgments

- [AI4Bharat](https://ai4bharat.iitm.ac.in/) for Indic-ASR models  
- [Hugging Face Transformers](https://huggingface.co/)  
- [YouTube-DLP](https://github.com/yt-dlp/yt-dlp)
