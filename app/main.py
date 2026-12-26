import os
import time
import uuid
from datetime import datetime, timedelta

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:Sarathi45@localhost:5432/chat_app")
API_KEY = os.getenv("API_KEY", "key_arun_12345")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MAX_WINDOW_TOKENS = int(os.getenv("MAX_WINDOW_TOKENS", "500"))
RATE_LIMIT_PER_HOUR = int(os.getenv("RATE_LIMIT_PER_HOUR", "20"))
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.6-flash")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class ChatSession(Base):
    __tablename__ = "sessions"
    id = Column(String, primary_key=True, index=True)
    title = Column(String, default="New Chat")
    total_tokens = Column(Integer, default=0)
    total_cost = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    messages = relationship("Message", back_populates="session", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("sessions.id"), index=True)
    role = Column(String)
    content = Column(Text)
    tokens = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    session = relationship("ChatSession", back_populates="messages")


class RateLimitLog(Base):
    __tablename__ = "rate_limit_logs"
    id = Column(Integer, primary_key=True, index=True)
    api_key = Column(String, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(bind=engine)

app = FastAPI(title="Task 2 AI Chat API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def verify_api_key(x_api_key: str = Header(None)):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


def estimate_tokens(text):
    return max(1, len(text.split()) * 4 // 3)


def check_rate_limit(db, api_key):
    one_hour_ago = datetime.utcnow() - timedelta(hours=1)
    logs = (
        db.query(RateLimitLog)
        .filter(RateLimitLog.api_key == api_key, RateLimitLog.created_at >= one_hour_ago)
        .order_by(RateLimitLog.created_at.asc())
        .all()
    )
    if len(logs) >= RATE_LIMIT_PER_HOUR:
        oldest = logs[0].created_at
        retry_after = int(max(1, 3600 - (datetime.utcnow() - oldest).total_seconds()))
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    db.add(RateLimitLog(api_key=api_key))
    db.commit()


def build_window(messages, max_tokens=MAX_WINDOW_TOKENS):
    window = []
    used = 0
    for m in reversed(messages):
        t = m.tokens or estimate_tokens(m.content)
        if used + t > max_tokens and window:
            break
        window.append({"role": m.role, "content": m.content})
        used += t
    window.reverse()
    return window


def stream_gemini(messages):
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key":
        demo = "GEMINI_API_KEY is not set in .env yet. Please add your key and restart the server."
        for word in demo.split(" "):
            yield word + " "
            time.sleep(0.05)
        return

    try:
        client = OpenAI(
            api_key=GEMINI_API_KEY,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            stream=True,
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        yield f"Error calling Gemini API: {str(e)}"


class SessionCreate(BaseModel):
    title: str = "New Chat"


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def root():
    return {"status": "ok", "message": "Task 2 AI Chat API is running"}


@app.get("/sessions")
def list_sessions(db: Session = Depends(get_db), api_key: str = Depends(verify_api_key)):
    sessions = db.query(ChatSession).order_by(ChatSession.created_at.desc()).all()
    return [
        {
            "id": s.id,
            "title": s.title,
            "total_tokens": s.total_tokens or 0,
            "total_cost": round(s.total_cost or 0.0, 6),
            "created_at": s.created_at,
        }
        for s in sessions
    ]


@app.post("/sessions")
def create_session(
    body: SessionCreate,
    db: Session = Depends(get_db),
    api_key: str = Depends(verify_api_key),
):
    session_id = uuid.uuid4().hex[:8]
    session = ChatSession(id=session_id, title=body.title or "New Chat")
    db.add(session)
    db.commit()
    db.refresh(session)
    return {"id": session.id, "title": session.title}


@app.get("/sessions/{session_id}/messages")
def get_messages(
    session_id: str,
    db: Session = Depends(get_db),
    api_key: str = Depends(verify_api_key),
):
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    msgs = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .all()
    )
    return {
        "session_id": session.id,
        "total_tokens": session.total_tokens or 0,
        "total_cost": round(session.total_cost or 0.0, 6),
        "messages": [
            {"id": m.id, "role": m.role, "content": m.content, "tokens": m.tokens}
            for m in msgs
        ],
    }


@app.post("/sessions/{session_id}/chat")
def chat(
    session_id: str,
    body: ChatRequest,
    db: Session = Depends(get_db),
    api_key: str = Depends(verify_api_key),
):
    check_rate_limit(db, api_key)

    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    user_tokens = estimate_tokens(body.message)
    user_msg = Message(session_id=session_id, role="user", content=body.message, tokens=user_tokens)
    db.add(user_msg)
    db.commit()

    history = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .all()
    )
    prompt_messages = build_window(history)

    def generate():
        full_reply = ""
        for chunk in stream_gemini(prompt_messages):
            full_reply += chunk
            yield chunk

        bot_tokens = estimate_tokens(full_reply)
        bot_msg = Message(
            session_id=session_id,
            role="assistant",
            content=full_reply,
            tokens=bot_tokens,
        )
        db.add(bot_msg)

        session.total_tokens = (session.total_tokens or 0) + user_tokens + bot_tokens
        session.total_cost = (session.total_cost or 0.0) + ((user_tokens + bot_tokens) * 0.0000003)
        db.commit()

    return StreamingResponse(generate(), media_type="text/plain")