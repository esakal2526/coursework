import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import os
import torch
import matplotlib.pyplot as plt

from models.cnn_mnist import MNISTCNN
from explain.gradcam import GradCAM
from explain.lime_explain import LimeImageExplainerWrapper


def visualize_sample(sample_path, model, device, out_dir):
    sample = torch.load(sample_path)
    image = sample["image"].to(device)
    true_label = sample["true_label"]
    pred_label = sample["pred_label"]
    conf = sample["confidence"]

    # ---- Grad-CAM ----
    gradcam = GradCAM(model, model.last_conv)
    cam = gradcam.generate(image.unsqueeze(0), pred_label)
    cam_overlay = gradcam.overlay(cam, image)

    # ---- LIME ----
    lime = LimeImageExplainerWrapper(model, device)
    lime_img, _ = lime.explain(image, pred_label)

    # ---- Plot ----
    fig, axs = plt.subplots(1, 3, figsize=(10, 4))

    axs[0].imshow(image.squeeze().cpu(), cmap="gray")
    axs[0].set_title("Original")
    axs[0].axis("off")

    axs[1].imshow(cam_overlay)
    axs[1].set_title("Grad-CAM")
    axs[1].axis("off")

    lime_vis = lime_img

    if lime_vis.ndim > 3:
        lime_vis = lime_vis.squeeze()

    if lime_vis.ndim == 3 and lime_vis.shape[2] == 1:
        lime_vis = lime_vis[:, :, 0]

    axs[2].imshow(lime_vis, cmap="gray" if lime_vis.ndim == 2 else None)
    axs[2].set_title("LIME")
    axs[2].axis("off")

    fig.suptitle(
        f"True: {true_label} | Pred: {pred_label} | Conf: {conf:.2f}"
    )
    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.basename(sample_path).replace(".pt", ".png")
    plt.savefig(os.path.join(out_dir, filename), bbox_inches="tight")
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MNISTCNN(num_classes=5).to(device)
    model.load_state_dict(torch.load("models/weights/mnist_cnn.pth", map_location=device))
    model.eval()

    for group in ["correct", "wrong"]:
        sample_dir = f"eval/samples/{group}"
        out_dir = f"eval/visuals/{group}"

        for file in os.listdir(sample_dir):
            if file.endswith(".pt"):
                visualize_sample(
                    os.path.join(sample_dir, file),
                    model,
                    device,
                    out_dir
                )


if __name__ == "main":
    main()