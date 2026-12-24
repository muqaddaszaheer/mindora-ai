
from pathlib import Path
import pickle

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "chatbot_model.pkl"
HTML_PATH = BASE_DIR / "templates" / "index.html"

app = FastAPI(
    title="Mindora AI",
    description="An AI-powered general knowledge chatbot.",
    version="1.0.0"
)

# Load the trained chatbot model
try:
    with MODEL_PATH.open("rb") as file:
        model_data = pickle.load(file)

    vectorizer = model_data["vectorizer"]
    questions = model_data["questions"]
    answers = model_data["answers"]
    questions_vector = model_data["questions_vector"]

    if len(questions) != len(answers):
        raise ValueError("Questions and answers do not have matching lengths.")

    if questions_vector.shape[0] != len(questions):
        raise ValueError("The question vectors do not match the question list.")

except Exception as error:
    raise RuntimeError(f"Could not load chatbot model: {error}") from error


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    matched_question: str
    answer: str
    confidence: float


@app.get("/")
async def home():
    if not HTML_PATH.is_file():
        raise HTTPException(
            status_code=500,
            detail="Homepage file was not found."
        )

    return FileResponse(HTML_PATH, media_type="text/html")


@app.get("/health")
async def health():
    return {"status": "healthy", "app": "Mindora AI"}


@app.post("/ask", response_model=AnswerResponse)
def ask_chatbot(request: QuestionRequest):
    user_question = request.question.strip()

    if not user_question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    user_vector = vectorizer.transform([user_question])

    scores = cosine_similarity(
        user_vector,
        questions_vector
    ).flatten()

    best_index = int(scores.argmax())
    best_score = float(scores[best_index])

    if best_score < 0.2:
        return AnswerResponse(
            question=user_question,
            matched_question="None",
            answer="Sorry, I don't have a relevant answer. Please try asking another question.",
            confidence=best_score
        )

    return AnswerResponse(
        question=user_question,
        matched_question=questions[best_index],
        answer=str(answers[best_index]),
        confidence=best_score
    )
