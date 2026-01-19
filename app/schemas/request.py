from pydantic import BaseModel
from typing import List, Optional

class AnswerOption(BaseModel):
    answer: str
    correct: bool
    similarity: float = 0.0

class GeneratedQuestion(BaseModel):
    question: str
    answers: List[AnswerOption]

class GenerationResponse(BaseModel):
    questions: List[GeneratedQuestion]
    # Useful for debugging which model was actually used
    model_used: Optional[str] = None