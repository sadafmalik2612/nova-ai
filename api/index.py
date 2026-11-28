"""Nova AI Workspace - FastAPI backend for Vercel (streams Groq responses)."""

import os
from typing import List, Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = 0.3
MAX_HISTORY_MESSAGES = 20

SYSTEM_PROMPT = """
You are a professional AI assistant.

Rules:
- Answer clearly and professionally.
- Use Markdown formatting.
- Explain technical concepts with examples.
- Use headings and bullet points where useful.
- Provide complete Python code when requested.
- Maintain conversation context.
"""

app = FastAPI()


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Turn]


def to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(to_text(c) for c in content)
    if isinstance(content, dict):
        return str(content.get("text", ""))
    return ""


@app.get("/{path:path}")
def health():
    return {"ok": True, "key_configured": bool(os.getenv("GROQ_API_KEY"))}


@app.post("/{path:path}")
def chat(req: ChatRequest):
    if not os.getenv("GROQ_API_KEY"):
        return JSONResponse(
            {"error": "GROQ_API_KEY is not set. Add it in Vercel -> Settings -> Environment Variables, then redeploy."},
            status_code=500,
        )

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for t in req.messages[-MAX_HISTORY_MESSAGES:]:
        if not t.content.strip():
            continue
        messages.append(HumanMessage(content=t.content) if t.role == "user" else AIMessage(content=t.content))

    model = ChatGroq(model=MODEL_NAME, temperature=TEMPERATURE, timeout=60, max_retries=2)

    def stream():
        try:
            for chunk in model.stream(messages):
                text = to_text(chunk.content)
                if text:
                    yield text
        except Exception as e:
            print(f"Groq error: {type(e).__name__}: {e}")
            yield "\n\n**Something went wrong while contacting the model. Please try again.**"

    return StreamingResponse(
        stream(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
