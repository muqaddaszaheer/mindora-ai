"""Build chatbot_model.pkl from the dataset. Run again after editing the .txt file."""
from pathlib import Path
import pickle

from matcher import build_model

MODEL_PATH = Path(__file__).resolve().parent / "chatbot_model.pkl"

if __name__ == "__main__":
    model = build_model()
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    print("Model saved with", len(model["records"]), "question-answer pairs.")
