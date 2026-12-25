"""Knowledge-base retrieval: read the dataset, rank with TF-IDF, verify the match."""
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path
import pickle
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET_PATH = Path(__file__).resolve().parent / "1000_general_knowledge_questions.txt"

# Lead-in phrases used by some dataset questions; they carry no meaning.
LEAD_INS = re.compile(
    r"^(which (scientific term or fact|computing concept|ai term or method) answers this question"
    r"|which person, event, or civilization is associated with this historical clue"
    r"|identify the place described by this geography question"
    r"|answer this pakistan general-knowledge clue"
    r"|which sport or rule is identified by this clue"
    r"|which health or anatomy fact answers this clue)\s*:\s*", re.IGNORECASE)

# Words that do not change what is being asked.
STOPWORDS = set("""a an the is are was were be been of in on at to for by with and or as its it this that
these those what which who whom whose when where how why do does did can could would should will
name named called tell me please give define definition meaning mean known i you your about
s from into there their has have had approximately commonly""".split())

SYNONYMS = {"biggest": "largest", "tallest": "highest", "meaning": "define", "cpu's": "cpu",
            "invented": "invent", "inventor": "invent", "discovered": "discover",
            "painted": "paint", "painter": "paint", "wrote": "write", "written": "write",
            "author": "write", "located": "locate"}
ROMAN = {"ii": "2", "iii": "3"}
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def load_dataset(path=DATASET_PATH):
    records, category, pending = [], None, None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if m := re.match(r"^(.+?)\s*\(\d+\s+QUESTIONS?\)$", line, re.IGNORECASE):
            category, pending = m[1].strip(), None
        elif m := re.match(r"^\d+\.\s+(.+)$", line):
            pending = m[1].strip()
        elif (m := re.match(r"^Answer:\s*(.+)$", line, re.IGNORECASE)) and pending and category:
            records.append({"category": category, "question": pending, "answer": m[1].strip()})
            pending = None
    return records


def normalize(text):
    text = LEAD_INS.sub("", text.strip()).lower().replace("’", "'")
    text = re.sub(r"\bworld war (ii|i|one|two)\b",
                  lambda m: "world war " + ("2" if m[1] in ("ii", "two") else "1"), text)
    text = re.sub(r"\bwhat'?s\b", "what is", text)
    text = text.replace("'s ", " ").replace(",", "")
    text = re.sub(r"[^\w%+\-*/=^.° ]", " ", text)
    return " ".join(w.strip(".") for w in text.split()).strip()


def stem(word):
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokens(text):
    words = re.findall(r"[^\W\d_]+|\d+(?:\.\d+)?|[+\-*/=%^]", normalize(text))
    result = {stem(SYNONYMS.get(w, ROMAN.get(w, w))) for w in words if w not in STOPWORDS}
    if "capital" in result:
        result.discard("city")
    return result


def numbers(text):
    return [ROMAN.get(n, n) for n in re.findall(r"\d+(?:\.\d+)?|\b(?:ii|iii)\b", normalize(text))]


def build_model():
    records = load_dataset()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    matrix = vectorizer.fit_transform([normalize(r["question"]) for r in records])
    return {"records": records, "vectorizer": vectorizer, "matrix": matrix}


def load_model(path=DATASET_PATH.with_name("chatbot_model.pkl")):
    """Load the saved model, or rebuild it if the file is missing or outdated."""
    try:
        with path.open("rb") as file:
            model = pickle.load(file)
        if model["records"] == load_dataset():
            return model
    except Exception:
        pass
    return build_model()


class Matcher:
    def __init__(self, model):
        self.records = model["records"]
        self.vectorizer = model["vectorizer"]
        self.matrix = model["matrix"]
        self.tokens = [tokens(r["question"]) for r in self.records]
        self.numbers = [numbers(r["question"]) for r in self.records]
        self.verbatim = {r["question"].lower(): i for i, r in enumerate(self.records)}
        self.exact = {}
        for i, r in enumerate(self.records):
            self.exact.setdefault(normalize(r["question"]), i)
        self.vocabulary = sorted(set().union(*self.tokens))
        counts = {}
        for words in self.tokens:
            for w in words:
                counts[w] = counts.get(w, 0) + 1
        self.weight = {w: 1 / (1 + 0.15 * min(c, 40)) for w, c in counts.items()}

    def _correct(self, word):
        """Fix small typing mistakes, only for long words the dataset never uses."""
        if word in self.weight or len(word) < 5 or not word.isalpha():
            return word
        close = get_close_matches(word, self.vocabulary, n=1, cutoff=0.82)
        return close[0] if close else word

    def _total(self, words):
        return sum(self.weight.get(w, 1.0) for w in words)

    def _suggest(self, indexes, limit=3):
        """Short, non-repeating question suggestions."""
        found = {}
        for i in indexes:
            text = LEAD_INS.sub("", self.records[i]["question"])
            stored = self.records[self.exact[normalize(text)]]["question"]
            text = LEAD_INS.sub("", stored)
            found.setdefault(normalize(text), text[0].upper() + text[1:])
            if len(found) == limit:
                break
        return list(found.values())

    def search(self, question):
        """Return (record or None, score, suggested questions)."""
        key = normalize(question)
        if question.strip().lower() in self.verbatim:
            return self.records[self.verbatim[question.strip().lower()]], 1.0, []
        if key in self.exact:
            return self.records[self.exact[key]], 1.0, []

        words = {self._correct(w) for w in tokens(question)}
        if not words:
            return None, 0.0, []
        wanted_numbers = numbers(question)
        similarity = cosine_similarity(
            self.vectorizer.transform([key]), self.matrix).ravel()

        accepted, related = [], []
        for i, candidate in enumerate(self.tokens):
            shared = words & candidate
            if not shared:
                continue
            asked = self._total(shared) / self._total(words)
            covered = self._total(shared) / self._total(candidate)
            score = 0.45 * asked + 0.35 * covered + 0.2 * float(similarity[i])
            related.append((score, i))
            # Accept only if every word the user asked about is in the stored
            # question, most of that question was asked, and the numbers agree.
            if words <= candidate and covered >= 0.6 and (
                    not wanted_numbers or wanted_numbers == self.numbers[i]):
                accepted.append((score, i))

        related.sort(reverse=True)
        suggestions = self._suggest([i for s, i in related if s >= 0.45])
        if not accepted:
            return None, 0.0, suggestions
        accepted.sort(reverse=True)
        best_score, best = accepted[0]
        # Two equally good questions with different answers means it is unclear.
        rivals = {self.records[i]["answer"].lower() for s, i in accepted if best_score - s < 0.02}
        if len(rivals) > 1:
            return None, 0.0, self._suggest([i for _, i in accepted])
        return self.records[best], round(min(best_score, 0.99), 3), []
