import torch
import matplotlib.pyplot as plt
import numpy as np
from data_loader import get_data
from model_counting import CountingNet

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
class_names = ['Square', 'Circle', 'Triangle U', 'Triangle R', 'Triangle D',
               'Triangle L']

model = CountingNet().to(device)
model.load_state_dict(torch.load("counting_net.pth"))
model.eval()

_, val_loader = get_data("data/labels.csv", "data", batch_size=5)
images, labels = next(iter(val_loader))

with torch.no_grad():
    outputs = model(images.to(device))

    # Split 60 outputs into 6 groups of 10 and select highest probability
    predictions = []
    for i in range(6):
        output_slice = outputs[:, i * 10: (i + 1) * 10]
        pred_amounts = torch.argmax(output_slice, dim=1)
        predictions.append(pred_amounts.cpu().numpy())

    predictions = np.array(predictions).T

plt.figure(figsize=(20, 10))
for i in range(5):
    plt.subplot(1, 5, i + 1)

    img = images[i][0].numpy()
    plt.imshow(img, cmap='gray')

    # Create formatted table: left-align names, right-align numbers
    header = f"{'Shape':<10} | {'GT':>2} | {'AI':>2}\n"
    line = "-" * 22 + "\n"
    text = header + line

    for j in range(6):
        actual = int(labels[i][j].item())
        pred = int(predictions[i][j])
        status = "OK" if actual == pred else "!!"
        text += f"{class_names[j]:<10} | {actual:>2} | {pred:>2} {status}\n"

    plt.title(text, fontsize=9, loc='left', family='monospace',
              bbox=dict(facecolor='white', alpha=0.8, linewidth=0))
    plt.axis('off')

plt.tight_layout()
plt.savefig("viz_counting_pro.png")
print("✅ Professional visualization saved as viz_counting_pro.png")
plt.show()

sample_img = images[0][0]
unique_values = torch.unique(sample_img)
print(f"Number of unique pixel values: {len(unique_values)}")
print(f"Sample values: {unique_values[:10]}")
