import matplotlib.pyplot as plt
from data_loader import get_data

train_loader, _ = get_data(csv_path="data/labels.csv", img_dir="data",
                           batch_size=16)

images, labels = next(iter(train_loader))

plt.figure(figsize=(12, 12))
class_names = ['Sqr', 'Cir', 'Up', 'Rt', 'Dn', 'Lt']

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(images[i][0], cmap='gray')

    curr_labels = labels[i].numpy().astype(int)

    # Display counts for each shape
    title_text = (f"S:{curr_labels[0]} C:{curr_labels[1]}\n"
                  f"U:{curr_labels[2]} R:{curr_labels[3]} D:{curr_labels[4]} L:{curr_labels[5]}")

    plt.title(title_text, fontsize=9)
    plt.axis('off')

plt.tight_layout()
print("🖼️ Generating sample visualization...")
plt.show()
