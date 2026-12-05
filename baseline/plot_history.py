import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("logs/training_history.csv")

# 1. Training and validation loss
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["train_loss"], label="Training Loss")
plt.plot(df["epoch"], df["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet-18: Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig("logs/loss_curve.png", dpi=300)
plt.show()

# 2. Training and validation accuracy
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["train_accuracy"], label="Training Accuracy")
plt.plot(df["epoch"], df["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("ResNet-18: Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("logs/accuracy_curve.png", dpi=300)
plt.show()

print("Plots saved in logs/")
