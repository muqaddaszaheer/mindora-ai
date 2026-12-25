"""Run: python test_chatbot.py"""
from matcher import Matcher, load_model

matcher = Matcher(load_model())

assert len(matcher.records) == 1000
for record in matcher.records:
    found = matcher.search(record["question"])[0]
    assert found and found["answer"] == record["answer"], record["question"]

for text, answer in [("What is the capital of Pakistan?", "Islamabad"),
                     ("pakistan national animal", "Markhor"),
                     ("cpu stands for?", "Central Processing Unit"),
                     ("when did world war 1 begin", "1914")]:
    assert matcher.search(text)[0]["answer"] == answer, text

for text in ["What is technology?", "capital of Atlantis", "best pizza recipe",
             "why is the sky blue", "what is 19% of 250", "hello"]:
    assert matcher.search(text)[0] is None, text

print("All tests passed.")
