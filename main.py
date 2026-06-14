from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
import requests
import edge_tts
import uuid
import os
import asyncio

app = FastAPI()

WHISPER_KEY = os.getenv("GROQ_WHISPER_KEY")
LLM_KEY = os.getenv("GROQ_LLM_KEY")

WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
LLM_URL = "https://api.groq.com/openai/v1/chat/completions"


@app.get("/")
def root():
    return {"status": "ESP Voice AI Running"}


@app.post("/voice")
async def voice(file: UploadFile = File(...)):

    audio = await file.read()

    # ---------------- WHISPER ----------------
    w = requests.post(
        WHISPER_URL,
        headers={"Authorization": f"Bearer {WHISPER_KEY}"},
        files={"file": ("audio.wav", audio, "audio/wav")},
        data={"model": "whisper-large-v3"}
    )

    text = w.json().get("text", "")
    print("USER:", text)

    # ---------------- LLM ----------------
    r = requests.post(
        LLM_URL,
        headers={
            "Authorization": f"Bearer {LLM_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful robot assistant."},
                {"role": "user", "content": text}
            ]
        }
    )

    reply = r.json()["choices"][0]["message"]["content"]
    print("AI:", reply)

    # ---------------- TTS ----------------
    filename = f"/tmp/{uuid.uuid4()}.mp3"

    tts = edge_tts.Communicate(reply, "en-US-AriaNeural")
    await tts.save(filename)

    audio_bytes = open(filename, "rb").read()

    return Response(content=audio_bytes, media_type="audio/mpeg")
