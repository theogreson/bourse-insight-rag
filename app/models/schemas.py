from pydantic import BaseModel, Field
from typing import Optional


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=20)
    thread_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


class SourceChunk(BaseModel):
    text: str
    document_name: str
    page: Optional[int] = None
    chunk_index: Optional[int] = None
    score: float
    cited: bool = False  # True si ce document est effectivement mentionné dans la réponse générée


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    route: str = "vector"
    thread_id: str = ""
    # noms de fichiers cités par le LLM dans sa réponse mais ne correspondant à aucune
    # source réellement récupérée -> citation potentiellement hallucinée, à ne pas afficher
    # comme fiable côté client
    unverifiable_citations: list[str] = []


class IngestResponse(BaseModel):
    documents_processed: int
    chunks_indexed: int


class SummarizeRequest(BaseModel):
    document_name: str
    language: Optional[str] = None


class SummarizeResponse(BaseModel):
    document_name: str
    summary: str
    chunks_used: int
