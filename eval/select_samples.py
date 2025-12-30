# eval/select_samples.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import os
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from models.cnn_mnist import MNISTCNN


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("eval/samples/correct", exist_ok=True)
    os.makedirs("eval/samples/wrong", exist_ok=True)

    # ---- Dataset ----
    transform = transforms.ToTensor()
    test_set = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    # ---- Model ----
    model = MNISTCNN(num_classes=5).to(device)
    model.load_state_dict(torch.load("models/weights/mnist_cnn.pth", map_location=device))
    model.eval()

    correct, wrong = 0, 0
    max_per_group = 5

    for idx, (img, label) in enumerate(test_set):
        if label >= 5:
            continue

        x = img.unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            pred = probs.argmax(dim=1).item()
            conf = probs[0, pred].item()

        sample = {
            "image": img,
            "true_label": label,
            "pred_label": pred,
            "confidence": conf,
        }

        if pred == label and correct < max_per_group:
            torch.save(sample, f"eval/samples/correct/sample_{correct}.pt")
            correct += 1

        elif pred != label and wrong < max_per_group:
            torch.save(sample, f"eval/samples/wrong/sample_{wrong}.pt")
            wrong += 1

        if correct >= max_per_group and wrong >= max_per_group:
            break

    print(f"Saved {correct} correct and {wrong} wrong samples.")


if __name__ == "__main__":
    main()