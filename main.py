# main.py
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from assistant import build_profile, chat_stream, get_resume_path

BASE_DIR = Path(__file__).parent

app = FastAPI(title="Resume Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # development ke liye; deploy par apna domain likhna
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],  # download ka file name frontend ko dikhe
)

# Server start hote hi resume folder se data nikal liya jata hai (ek baar)
PROFILE = build_profile()


class Msg(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    message: str
    history: list[Msg] = []


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/profile")
def profile():
    # Sidebar ke liye public info (phone yahan nahi bhej rahe)
    return {
        "name": PROFILE.get("name"),
        "headline": PROFILE.get("headline"),
        "location": PROFILE.get("location"),
        "email": PROFILE.get("email"),
        "links": PROFILE.get("links") or [],
        "skills": (PROFILE.get("skills") or [])[:8],
    }


@app.get("/resume")
def resume():
    # resume folder ki sabse nayi file download hoti hai
    try:
        path = get_resume_path()
    except FileNotFoundError:
        raise HTTPException(404, "Resume file not found in resume folder")
    name = (PROFILE.get("name") or "Resume").strip().replace(" ", "_")
    return FileResponse(path, filename=f"{name}_Resume{path.suffix}")


@app.post("/chat")
def chat(body: ChatIn):
    question = body.message.strip()
    if not question:
        raise HTTPException(400, "Message khaali hai")
    if len(question) > 500:
        raise HTTPException(400, "Message bahut lamba hai (max 500 characters)")

    history = [
        {"role": m.role, "content": m.content[:1000]}
        for m in body.history
        if m.role in ("user", "assistant")
    ][-8:]

    def stream():
        try:
            yield from chat_stream(PROFILE, history, question)
        except Exception:
            yield "\n\nSorry, I could not answer right now. Please try again in a moment."

    return StreamingResponse(
        stream(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )