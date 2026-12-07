
import numpy as np
import matplotlib.pyplot as plt
import torch

# Activation functions

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)

# Loss functions

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

# Test functions

print("Softmax:", np.round(softmax(np.array([2.0, 1.0, 0.1])), 3))
print("ReLU:", relu(np.array([-2, 0, 3])))
print("Sigmoid:", sigmoid(np.array([0, 1, -1])))
print("MSE:", mse(np.array([1, 0]), np.array([0.8, 0.2])))
print("Cross Entropy:", cross_entropy(np.array([1, 0]), np.array([0.8, 0.2])))

# PyTorch autograd verification

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

x = 2.0
t = 10.0

loss = (w * x + b - t) ** 2
loss.backward()

print("\nPyTorch Autograd")
print("w.grad:", w.grad.item())
print("b.grad:", b.grad.item())

# XOR dataset

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([[0], [1], [1], [0]])

# Initialize network weights

np.random.seed(42)

W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1) * np.sqrt(2 / 4)
b2 = np.zeros((1, 1))

# Training function

def train_model(learning_rate, epochs=5000):

    global W1, b1, W2, b2

    np.random.seed(42)

    W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
    b1 = np.zeros((1, 4))

    W2 = np.random.randn(4, 1) * np.sqrt(2 / 4)
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        # Forward pass

        hidden_input = np.dot(X, W1) + b1
        hidden_output = relu(hidden_input)

        final_input = np.dot(hidden_output, W2) + b2
        predictions = sigmoid(final_input)

        loss = cross_entropy(y, predictions)
        losses.append(loss)

        # Backpropagation

        output_error = (predictions - y) / len(X)
        dW2 = np.dot(hidden_output.T, output_error)
        db2 = np.sum(output_error, axis=0, keepdims=True)

        hidden_error = np.dot(output_error, W2.T)
        hidden_error = hidden_error * (hidden_input > 0)

        dW1 = np.dot(X.T, hidden_error)
        db1 = np.sum(hidden_error, axis=0, keepdims=True)

        # Gradient descent

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    return losses, predictions


# Train with different learning rates

loss_normal, predictions = train_model(0.5)

print("\nXOR Predictions:")
print(np.round(predictions.flatten(), 2))

loss_slow, _ = train_model(0.01)
loss_fast, _ = train_model(5)

# Plot loss curves

plt.figure(figsize=(9, 5))

plt.plot(loss_normal, label="Learning Rate 0.5")
plt.plot(loss_slow, label="Learning Rate 0.01")
plt.plot(loss_fast, label="Learning Rate 5")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Learning Rate Comparison")
plt.legend()
plt.grid()
plt.savefig("task1_loss_curve.png")
plt.show()

# Regularization concepts

print("\nRegularization Concepts")

print("Dropout: Randomly disables some neurons during training to reduce overfitting.")
print("BatchNorm: Normalizes layer inputs to make training more stable.")
print("Early Stopping: Stops training when validation performance stops improving.")
