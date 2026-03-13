import json
import random
import nltk
from nltk.stem.lancaster import LancasterStemmer

stemmer = LancasterStemmer()

# Load intents
with open("intents.json") as file:
    data = json.load(file)

# Preprocess patterns
words = []
labels = []
docs_x = []
docs_y = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        wrds = nltk.word_tokenize(pattern)
        words.extend(wrds)
        docs_x.append(wrds)
        docs_y.append(intent["tag"])
    if intent["tag"] not in labels:
        labels.append(intent["tag"])

words = [stemmer.stem(w.lower()) for w in words if w not in ["?"]]
words = sorted(list(set(words)))
labels = sorted(labels)

# Chat function
def chat():
    print("AI Chatbot is running! Type 'quit' to stop.")
    while True:
        inp = input("You: ")
        if inp.lower() == "quit":
            break

        # Match input with intents
        for i, doc in enumerate(docs_x):
            if inp.lower() in [w.lower() for w in doc]:
                tag = docs_y[i]
                for intent in data["intents"]:
                    if intent["tag"] == tag:
                        response = random.choice(intent["responses"])
                        print("Bot:", response)
                        break
                break
        else:
            print("Bot: I didn't understand that.")

chat()