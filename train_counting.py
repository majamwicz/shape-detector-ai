import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_data
from model_counting import CountingNet

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

train_loader, val_loader = get_data("data/labels.csv", "data", batch_size=32)

model = CountingNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(15):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.long().to(device)

        outputs = model(images)

        # Split 60 outputs into 6 groups of 10 (one per shape, counts 0-9)
        loss = 0
        for i in range(6):
            output_slice = outputs[:, i * 10: (i + 1) * 10]
            target_slice = labels[:, i]

            loss += criterion(output_slice, target_slice)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch [{epoch + 1}/15], Total Loss: {total_loss / len(train_loader):.4f}")

print("\n📊 Calculating Mean Absolute Error (MAE)...")

model.eval()
total_mae = 0
total_samples = 0

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        batch_mae = 0
        for i in range(6):
            output_slice = outputs[:, i * 10: (i + 1) * 10]
            predictions = torch.argmax(output_slice, dim=1)
            actual = labels[:, i]
            batch_mae += torch.abs(predictions - actual).float().mean().item()

        total_mae += batch_mae / 6
        total_samples += 1

final_mae = total_mae / total_samples
print(f"📊 MAE RESULT: {final_mae:.4f}")
print(f"Mean absolute error of {final_mae:.2f} shapes per class.")

torch.save(model.state_dict(), "counting_net.pth")
print("✅ Success! Counting model saved.")
