
import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from transformers import AutoTokenizer


# 1. Sample text dataset

data = {
    "text": [
        "I love this product",
        "This is an amazing experience",
        "The service is excellent",
        "I am very happy",
        "This is wonderful",
        "I really enjoyed it",
        "The product is fantastic",
        "I hate this product",
        "This is a terrible experience",
        "The service is very bad",
        "I am very disappointed",
        "This is horrible",
        "I regret buying this",
        "The product is useless",
        "I am unhappy"
    ],

    "sentiment": [
        1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0
    ]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df.head())


# 2. Text preprocessing

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_text"] = df["text"].apply(clean_text)

print("\nCleaned Text:")
print(df["clean_text"].head())


# 3. TF-IDF Vectorization

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["clean_text"])

y = df["sentiment"]

print("\nTF-IDF Shape:", X.shape)

print("Vocabulary:", vectorizer.get_feature_names_out())


# 4. Train and test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# 5. Train sentiment classification model

model = LogisticRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nSentiment Model Accuracy:", accuracy)


# 6. Test new sentences

test_sentences = [
    "I love this amazing product",
    "This is a horrible product"
]

cleaned_sentences = [
    clean_text(sentence) for sentence in test_sentences
]

test_vectors = vectorizer.transform(cleaned_sentences)

results = model.predict(test_vectors)

print("\nSentiment Predictions:")

for sentence, result in zip(test_sentences, results):

    if result == 1:
        print(sentence, "-> Positive")
    else:
        print(sentence, "-> Negative")


# 7. Word embeddings

print("\nWord Embedding Concept")

print("Word embeddings represent words as numerical vectors.")
print("Similar words can have similar vector representations.")


# 8. Hugging Face tokenizer

print("\nHugging Face Tokenizer")

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

sentence = "I love learning Artificial Intelligence"

tokens = tokenizer.tokenize(sentence)

token_ids = tokenizer.encode(sentence)

print("Original Text:", sentence)
print("Tokens:", tokens)
print("Token IDs:", token_ids)


# 9. BERT vs GPT

print("\nBERT vs GPT")

print("BERT: Understands context using both left and right context.")
print("GPT: Generates text by predicting the next token.")
