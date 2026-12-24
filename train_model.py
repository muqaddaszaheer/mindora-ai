from pathlib import Path
import pickle
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "1000_general_knowledge_questions.txt"
MODEL_PATH = BASE_DIR / "chatbot_model.pkl"

def load_dataset():
    text = DATASET_PATH.read_text(encoding="utf-8-sig", errors="replace")
    questions = []
    answers = []
    current_question = None

    for line in text.splitlines():
        line = line.strip()

        q = re.match(r"^\d+\.\s+(.+)$", line)
        a = re.match(r"^Answer:\s*(.*)$", line, re.IGNORECASE)

        if q:
            current_question = q.group(1).strip()
        elif a and current_question:
            answer = a.group(1).strip()
            if answer:
                questions.append(current_question)
                answers.append(answer)
            current_question = None

    return questions, answers

def main():
    questions, answers = load_dataset()

    if not questions:
        raise ValueError("No question-answer pairs found.")

    extra_data = [
        ("What is science?", "Science is the systematic study of the natural world through observation, experiments, and evidence."),
        ("What is mathematics?", "Mathematics is the study of numbers, quantities, shapes, patterns, and relationships."),
        ("What is artificial intelligence?", "Artificial intelligence (AI) enables computer systems to perform tasks that normally require human intelligence, such as learning, reasoning, and problem-solving."),
        ("What is AI?", "Artificial intelligence (AI) enables computer systems to perform tasks that normally require human intelligence, such as learning, reasoning, and problem-solving."),
        ("What is the capital of Pakistan?", "Islamabad is the capital of Pakistan.")
    ]

    for q, a in extra_data:
        questions.append(q)
        answers.append(a)

    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("character", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))
    ])

    questions_vector = vectorizer.fit_transform(questions)

    model_data = {
        "vectorizer": vectorizer,
        "questions": questions,
        "answers": answers,
        "questions_vector": questions_vector
    }

    temp_path = MODEL_PATH.with_suffix(".tmp")
    with temp_path.open("wb") as file:
        pickle.dump(model_data, file)

    temp_path.replace(MODEL_PATH)

    print("SUCCESS: Chatbot model trained successfully.")
    print("Total questions:", len(questions))
    print("Total answers:", len(answers))
    print("Model saved:", MODEL_PATH.name)

if __name__ == "__main__":
    main()
