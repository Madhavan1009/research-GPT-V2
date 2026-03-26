from pydantic import BaseModel, Field
from typing import Optional


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=300, strip_whitespace=True)
    format: str = Field(default="summary", pattern="^(summary|keypoints|eli5|report|tweet)$")
    mode: str = Field(default="research", pattern="^(research|chat)$")


class SourceMeta(BaseModel):
    name: str
    confidence: int
    note: str


class ResearchResponse(BaseModel):
    summary: str
    keyPoints: list[str]
    pros: list[str]
    cons: list[str]
    followUpQuestions: list[str]
    sources: list[SourceMeta] = []
    accuracyScore: int
    conflictNote: str
    voiceSummary: str


class ErrorResponse(BaseModel):
    detail: str
    code: str
