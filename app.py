
from pathlib import Path
import pickle
import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "chatbot_model.pkl"
HTML_PATH = BASE_DIR / "templates" / "index.html"
DATASET_PATH = BASE_DIR / "1000_general_knowledge_questions.txt"


# Create FastAPI application
app = FastAPI(
    title="Mindora AI",
    description="An AI-powered general knowledge learning platform.",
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
        raise ValueError("Questions and answers have different lengths.")

    if questions_vector.shape[0] != len(questions):
        raise ValueError("Question vectors do not match the questions.")

except Exception as error:
    raise RuntimeError(
        f"Could not load chatbot model: {error}"
    ) from error


# Request and response models
class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    matched_question: str
    answer: str
    confidence: float


# Homepage
@app.get("/")
async def home():
    if not HTML_PATH.is_file():
        raise HTTPException(
            status_code=500,
            detail="Homepage file was not found."
        )

    return FileResponse(
        HTML_PATH,
        media_type="text/html"
    )


# Health check
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "app": "Mindora AI"
    }


# Load all dataset questions category-wise
@app.get("/questions")
async def get_questions():
    if not DATASET_PATH.is_file():
        raise HTTPException(
            status_code=500,
            detail="General knowledge dataset was not found."
        )

    try:
        text = DATASET_PATH.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        topics = []
        current_topic = None
        current_question = None

        for line in text.splitlines():
            line = line.strip()

            if not line:
                continue

            # Read category headings, such as:
            # SCIENCE & TECHNOLOGY (100 QUESTIONS)
            category_match = re.match(
                r"^(.+?)\s*\(\d+\s+QUESTIONS?\)$",
                line,
                re.IGNORECASE
            )

            if category_match:
                current_topic = {
                    "name": category_match.group(1).strip(),
                    "questions": []
                }

                topics.append(current_topic)
                current_question = None
                continue

            # Read numbered questions
            question_match = re.match(
                r"^\d+\.\s+(.+)$",
                line
            )

            if question_match:
                current_question = question_match.group(1).strip()
                continue

            # Read answers
            answer_match = re.match(
                r"^Answer:\s*(.*)$",
                line,
                re.IGNORECASE
            )

            if answer_match and current_question and current_topic:
                answer = answer_match.group(1).strip()

                if answer:
                    current_topic["questions"].append({
                        "question": current_question,
                        "answer": answer
                    })

                current_question = None

        # Remove categories that contain no complete question-answer pairs
        topics = [
            topic for topic in topics
            if topic["questions"]
        ]

        total_questions = sum(
            len(topic["questions"])
            for topic in topics
        )

        if total_questions == 0:
            raise HTTPException(
                status_code=500,
                detail="No complete question-answer pairs were found."
            )

        return {
            "total_questions": total_questions,
            "topics": topics
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read the question dataset: {error}"
        ) from error


# Chatbot endpoint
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

    # Avoid returning answers for weak matches
    if best_score < 0.2:
        return AnswerResponse(
            question=user_question,
            matched_question="None",
            answer=(
                "Sorry, I don't have a relevant answer. "
                "Please try asking another question."
            ),
            confidence=best_score
        )

    return AnswerResponse(
        question=user_question,
        matched_question=questions[best_index],
        answer=str(answers[best_index]),
        confidence=best_score
    )
