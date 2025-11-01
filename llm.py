# ==============================
# Install required libraries
# ==============================
!pip install git+https://github.com/openai/whisper.git
!pip install transformers datasets soundfile
# ==============================
# Import libraries
# ==============================
import whisper
from transformers import pipeline
from google.colab import files
# ==============================
# Load Whisper ASR model
# Options: tiny, base, small, medium, large
# small = good balance of speed & accuracy
# ==============================
model = whisper.load_model("small")
# ==============================
# Upload your audio file (.wav, .mp3, .m4a, etc.)
# ==============================
uploaded = files.upload()
audio_path = list(uploaded.keys())[0]
# ==============================
# Transcribe audio → text
# ==============================
result = model.transcribe(audio_path)
transcript = result["text"]
print("===== TRANSCRIPT =====")
print(transcript)
# ==============================
# Load summarization model
# facebook/bart-large-cnn = good for general summaries
# ==============================
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
# ==============================
# Summarize transcript
# Handles long transcripts by chunking
# ==============================
def summarize_text(text, chunk_size=1000):
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    summaries = summarizer(chunks, max_length=150, min_length=50, do_sample=False)
    return " ".join([s['summary_text'] for s in summaries])

summary = summarize_text(transcript)

print("\n===== SUMMARY =====")
print(summary)
# ==============================
# Download audio from YouTube (Hardcoded link)
# ==============================
!pip install yt-dlp

import yt_dlp

# Paste your YouTube lecture/meeting link here directly
youtube_url = "https://www.youtube.com/watch?v=KuW7Zd2sBow"

# Download audio as MP3
ydl_opts = {
    'format': 'bestaudio/best',
    'outtmpl': 'youtube_audio.%(ext)s',
    'postprocessors': [{
        'key': 'FFmpegExtractAudio',
        'preferredcodec': 'mp3',
        'preferredquality': '192',
    }],
}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    ydl.download([youtube_url])

audio_path = "youtube_audio.mp3"
print("YouTube audio downloaded:", audio_path)
# Transcribe the downloaded YouTube audio
result = model.transcribe("youtube_audio.mp3")
transcript = result["text"]

print("===== TRANSCRIPT =====")
print(transcript)
# Summarize transcript (with chunking for long text)
def summarize_text(text, chunk_size=1000):
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    summaries = summarizer(chunks, max_length=150, min_length=50, do_sample=False)
    return " ".join([s['summary_text'] for s in summaries])

summary = summarize_text(transcript)

print("\n===== SUMMARY =====")
print(summary)

