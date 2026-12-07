
import torch
import time
import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# 1. Load dataset

dataset = load_dataset("nyu-mll/glue", "sst2")

train_data = dataset["train"].select(range(600))
val_data = dataset["validation"].select(range(200))

train_texts = list(train_data["sentence"])
train_labels = list(train_data["label"])

val_texts = list(val_data["sentence"])
val_labels = list(val_data["label"])

print("Training samples:", len(train_texts))
print("Validation samples:", len(val_texts))


# 2. Load tokenizer

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("First training sentence:", train_texts[0])
print("Data type:", type(train_texts[0]))

train_tokens = tokenizer(
    train_texts,
    padding="max_length",
    truncation=True,
    max_length=64,
    return_tensors="pt"
)

val_tokens = tokenizer(
    val_texts,
    padding="max_length",
    truncation=True,
    max_length=64,
    return_tensors="pt"
)


# 3. Create PyTorch datasets

train_dataset = TensorDataset(
    train_tokens["input_ids"],
    train_tokens["attention_mask"],
    torch.tensor(train_labels)
)

val_dataset = TensorDataset(
    val_tokens["input_ids"],
    val_tokens["attention_mask"],
    torch.tensor(val_labels)
)

train_loader = DataLoader(
    train_dataset, batch_size=16, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=16
)


# 4. Load pretrained DistilBERT

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=2e-5
)


# 5. Fine-tuning for 2 epochs

start_time = time.time()

print("Starting fine-tuning...")
print("Device:", device)
print("Total batches:", len(train_loader))

for epoch in range(2):

    model.train()

    total_loss = 0

    for input_ids, attention_mask, labels in train_loader:

        print("Training batch started...")

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1} Loss: "
        f"{total_loss / len(train_loader):.4f}"
    )

training_time = time.time() - start_time

print("Training Time:", round(training_time, 2), "seconds")


# 6. Evaluate model

model.eval()

all_predictions = []
all_labels = []

start_time = time.time()

with torch.no_grad():

    for input_ids, attention_mask, labels in val_loader:

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits, dim=1
        )

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

inference_time = time.time() - start_time

transformer_accuracy = accuracy_score(
    all_labels, all_predictions
)

transformer_f1 = f1_score(
    all_labels, all_predictions, average="macro"
)

print("\nTRANSFORMER RESULTS")
print("Accuracy:", round(transformer_accuracy, 4))
print("Macro F1:", round(transformer_f1, 4))
print("Inference Time:", round(inference_time, 2), "seconds")


# 7. Save fine-tuned model

model.save_pretrained("fine_tuned_distilbert")
tokenizer.save_pretrained("fine_tuned_distilbert")

print("\nModel saved successfully")


# 8. TF-IDF comparison

vectorizer = TfidfVectorizer(max_features=3000)

start_time = time.time()

X_train = vectorizer.fit_transform(train_texts)
X_val = vectorizer.transform(val_texts)

tfidf_model = LogisticRegression(max_iter=1000)

tfidf_model.fit(X_train, train_labels)

tfidf_training_time = time.time() - start_time

start_time = time.time()

tfidf_predictions = tfidf_model.predict(X_val)

tfidf_inference_time = time.time() - start_time

tfidf_accuracy = accuracy_score(
    val_labels, tfidf_predictions
)

tfidf_f1 = f1_score(
    val_labels, tfidf_predictions, average="macro"
)


# 9. Final comparison

print("\nMODEL COMPARISON")

print("Metric          Transformer       TF-IDF")

print(
    "Accuracy       ",
    round(transformer_accuracy, 4),
    "          ",
    round(tfidf_accuracy, 4)
)

print(
    "Macro F1       ",
    round(transformer_f1, 4),
    "          ",
    round(tfidf_f1, 4)
)

print(
    "Training Time  ",
    round(training_time, 2),
    "          ",
    round(tfidf_training_time, 2)
)

print(
    "Inference Time ",
    round(inference_time, 2),
    "          ",
    round(tfidf_inference_time, 2)
)
