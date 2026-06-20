import tkinter as tk
from tkinter import scrolledtext

import nltk
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from faq_data import faqs

# Download tokenizer once
nltk.download('punkt')

questions = list(faqs.keys())

# Text preprocessing
def preprocess(text):
    tokens = word_tokenize(text.lower())
    return " ".join(tokens)

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# Find best answer
def get_response(user_query):

    processed_query = preprocess(user_query)

    query_vector = vectorizer.transform([processed_query])

    similarity = cosine_similarity(
        query_vector,
        faq_vectors
    )

    best_match = similarity.argmax()

    score = similarity[0][best_match]

    if score < 0.2:
        return "Sorry, I couldn't find a suitable answer."

    return faqs[questions[best_match]]

# Send message
def send_message():

    user_text = user_entry.get()

    if not user_text.strip():
        return

    chat_area.insert(
        tk.END,
        f"You: {user_text}\n"
    )

    response = get_response(user_text)

    chat_area.insert(
        tk.END,
        f"Bot: {response}\n\n"
    )

    user_entry.delete(0, tk.END)

# GUI
root = tk.Tk()
root.title("FAQ Chatbot")
root.geometry("700x500")

title = tk.Label(
    root,
    text="FAQ Chatbot using NLP",
    font=("Arial", 16, "bold")
)
title.pack(pady=10)

chat_area = scrolledtext.ScrolledText(
    root,
    width=80,
    height=20
)
chat_area.pack(padx=10, pady=10)

user_entry = tk.Entry(
    root,
    width=60,
    font=("Arial", 12)
)
user_entry.pack(side=tk.LEFT, padx=10, pady=10)

send_btn = tk.Button(
    root,
    text="Send",
    command=send_message
)
send_btn.pack(side=tk.LEFT)

root.mainloop()
print("Program Started")