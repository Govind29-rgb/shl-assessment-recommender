"""FastAPI service: GET /health and POST /chat (see CONTRACT.md)."""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .agent import Agent
from .catalog import Catalog

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="SHL Assessment Recommender")

# Loading the catalog and building the BM25 index takes well under a second and needs no network.
CATALOG = Catalog.load()
AGENT = Agent(CATALOG)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if req.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="The last message must be from the user.")
    messages = [m.model_dump() for m in req.messages]
    result = await run_in_threadpool(AGENT.respond, messages)
    return ChatResponse(**result)
