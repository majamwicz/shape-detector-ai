import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_data
from model import ShapeNet
import matplotlib.pyplot as plt

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 Using device: {device}")

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

train_loader, val_loader = get_data("data/labels.csv", "data",
                                    batch_size=BATCH_SIZE)

model = ShapeNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

history_loss = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        # Convert counts to binary labels (presence/absence of each shape)
        binary_labels = (labels > 0).float().to(device)
        images = images.to(device)

        outputs = model(images)
        loss = criterion(outputs, binary_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    epoch_loss = total_loss / len(train_loader)
    history_loss.append(epoch_loss)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {total_loss / len(train_loader):.4f}")

print("✅ Training completed!")

plt.figure(figsize=(10, 5))
plt.plot(history_loss, marker='o', color='b', label='Training Loss')
plt.title('Learning Curve - Task 1 (Classification)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.legend()
plt.savefig("loss_plot.png")
plt.show()

torch.save(model.state_dict(), "shape_net.pth")
print("💾 Model saved as shape_net.pth")

# Evaluation
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        binary_labels = (labels > 0).float()

        outputs = model(images)
        probs = torch.sigmoid(outputs)

        # Top-2 predictions (following project requirements)
        _, predicted_indices = torch.topk(probs, 2, dim=1)

        for i in range(images.size(0)):
            actual_indices = (binary_labels[i] == 1).nonzero(as_tuple=True)[0]
            pred_set = set(predicted_indices[i].cpu().numpy())
            act_set = set(actual_indices.cpu().numpy())

            if pred_set == act_set:
                correct += 1
            total += 1

accuracy = 100 * correct / total
print(f"📊 Accuracy: {accuracy:.2f}%")
