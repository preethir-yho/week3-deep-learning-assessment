
import numpy as np
import csv
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# 1. Load dataset

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset shape:", X.shape)


# 2. Split dataset

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# 3. Scale features

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# 4. Create CSV files

def save_csv(filename, X, y):
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)

        for features, label in zip(X, y):
            writer.writerow(list(features) + [label])


save_csv("train.csv", X_train, y_train)
save_csv("validation.csv", X_val, y_val)


# 5. Create CsvDataset class

class CsvDataset(Dataset):

    def __init__(self, filename):
        self.data = np.loadtxt(filename, delimiter=",")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        features = self.data[index, :-1]
        label = self.data[index, -1]

        features = torch.tensor(features, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.float32)

        return features, label


train_dataset = CsvDataset("train.csv")
val_dataset = CsvDataset("validation.csv")


# 6. Create DataLoaders

train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)


# 7. Create neural network

class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

# Count parameters

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Total Parameters:", total_parameters)


# 8. Loss function and optimizer

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)


# 9. Training loop with early stopping

best_accuracy = 0
patience = 6
counter = 0

train_losses = []

for epoch in range(40):

    model.train()

    total_loss = 0

    for features, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(features).squeeze(1)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    train_losses.append(average_loss)

    # Validation

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in val_loader:

            outputs = model(features).squeeze(1)

            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total

    print(
        f"Epoch {epoch + 1}/40 "
        f"Loss: {average_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    # Early stopping

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        counter = 0

        torch.save(model.state_dict(), "best_model.pth")

    else:

        counter += 1

    if counter >= patience:

        print("Early stopping triggered")
        break


# 10. Load saved model

loaded_model = MLP()

loaded_model.load_state_dict(
    torch.load("best_model.pth", weights_only=True)
)

loaded_model.eval()


# Check loaded model accuracy

correct = 0
total = 0

with torch.no_grad():

    for features, labels in val_loader:

        outputs = loaded_model(features).squeeze(1)

        predictions = (torch.sigmoid(outputs) >= 0.5).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

pytorch_accuracy = correct / total

print("\nPyTorch Model Accuracy:", round(pytorch_accuracy, 4))


# 11. Compare with Logistic Regression

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train, y_train)

lr_predictions = logistic_model.predict(X_val)

lr_accuracy = accuracy_score(y_val, lr_predictions)

print("Logistic Regression Accuracy:", round(lr_accuracy, 4))
