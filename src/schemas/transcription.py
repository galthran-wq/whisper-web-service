from typing import Literal

from pydantic import BaseModel


class TranscriptionPartial(BaseModel):
    type: Literal["transcription_partial"] = "transcription_partial"
    text: str


class TranscriptionFinal(BaseModel):
    type: Literal["transcription_final"] = "transcription_final"
    text: str


class TranscriptionEnd(BaseModel):
    type: Literal["transcription_end"] = "transcription_end"


class TranscriptionError(BaseModel):
    type: Literal["error"] = "error"
    message: str
