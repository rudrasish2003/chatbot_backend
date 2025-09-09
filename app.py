import os
import uvicorn
import tempfile
import base64
import speech_recognition as sr
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, SystemMessage
from gtts import gTTS
from fastapi.middleware.cors import CORSMiddleware
from pydub import AudioSegment  # <-- Added for conversion

# Load env variables
load_dotenv()

app = FastAPI(title="Gemini Voice Chatbot API")

origins = ["*"]  # Allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7
)

recognizer = sr.Recognizer()

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat(req: ChatRequest):
    """Send text and get Gemini response"""
    try:
        messages = [
            SystemMessage(content="You are a helpful AI assistant. Provide clear, concise, and friendly responses."),
            HumanMessage(content=req.message)
        ]
        response = await llm.ainvoke(messages)
        return {"user": req.message, "assistant": response.content}
    except Exception as e:
        return {"error": str(e)}

@app.post("/voice")
async def voice_chat(file: UploadFile = File(...)):
    """Send audio file, transcribe, get Gemini response, and return TTS"""
    try:
        # Save uploaded audio to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Convert WebM/OGG to PCM WAV for SpeechRecognition
        wav_path = tmp_path.replace(".webm", ".wav")
        audio_segment = AudioSegment.from_file(tmp_path)  # autodetect format
        audio_segment = audio_segment.set_channels(1).set_frame_rate(16000)  # mono 16kHz
        audio_segment.export(wav_path, format="wav")

        # Transcribe with SpeechRecognition
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data, language="en-US")

        # Get Gemini response
        messages = [
            SystemMessage(content="You are a helpful AI assistant. Provide clear, concise, and friendly responses."),
            HumanMessage(content=text)
        ]
        response = await llm.ainvoke(messages)
        assistant_text = response.content

        # Convert Gemini response to speech
        tts = gTTS(assistant_text, lang="en")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tts_file:
            tts.save(tts_file.name)
            tts_path = tts_file.name

        # Encode audio as Base64
        with open(tts_path, "rb") as f:
            audio_base64 = base64.b64encode(f.read()).decode("utf-8")

        return {
            "transcription": text,
            "assistant": assistant_text,
            "audio_base64": audio_base64
        }

    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
