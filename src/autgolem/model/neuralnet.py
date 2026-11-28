import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import onnxruntime as ort
from sklearn.preprocessing import StandardScaler


class TorchNet(nn.Module):
    """Neural network with two hidden layers (4 and 3 neurons) for binary classification."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Network layers
        self.fc1 = nn.Linear(input_dim, 4)
        self.fc2 = nn.Linear(4, 3)
        self.fc3 = nn.Linear(3, output_dim)
        self.relu = nn.ReLU()

        # Scaler and loss history
        self.scaler = StandardScaler()
        self.losses = []

    def forward(self, x):
        # Forward pass (output is a logit, sigmoid is applied in the loss / prediction)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def standardize(self, X, fit=True):
        # Standardize the data with StandardScaler
        if fit:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def train_model(self, X, y, epochs=1000, lr=0.01):
        # Train the network with Adam and binary cross entropy loss
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        self.losses = []
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.forward(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
            self.losses.append(loss.item())

            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}")

    def plot_loss(self):
        # Plot the training loss against the number of epochs
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(self.losses) + 1), self.losses)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.grid(True)
        plt.show()

    def save_onnx(self, path="torchnet.onnx"):
        # Save the trained model in ONNX format
        self.eval()
        dummy_input = torch.randn(1, self.input_dim)
        torch.onnx.export(self, dummy_input, path,
                          input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
        print(f"Model saved to {path}")

    def predict_onnx(self, path, X):
        # Load the ONNX model and predict the class (0 or 1)
        session = ort.InferenceSession(path)
        X_scaled = self.standardize(X, fit=False).astype(np.float32)
        logits = session.run(None, {"input": X_scaled})[0]
        probs = 1 / (1 + np.exp(-logits))
        return (probs >= 0.5).astype(int).flatten(), probs.flatten()