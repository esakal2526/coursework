# run_pipeline.py

import os
import torch
from train_mnist import main as train_mnist_main
from eval.select_samples import main as select_samples_main
from eval.visualize import main as visualize_main

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def main():
    print("===== START PIPELINE =====")
    
    # ---- 1 Устройство ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- 2 Обучение модели ----
    model_path = "mnist_cnn.pth"
    if not os.path.exists(model_path):
        print("Training model...")
        train_mnist_main()
    else:
        print("Model already exists, skipping training.")

    # ---- 3 Выбор верных и ошибочных примеров ----
    print("Selecting correct and wrong samples...")
    select_samples_main()
    print("Samples saved in eval/samples/")

    # ---- 4 Визуализация Grad-CAM и LIME ----
    print("Generating visualizations (Grad-CAM + LIME)...")
    visualize_main()
    print("Visualizations saved in eval/visuals/")

    print("===== PIPELINE FINISHED =====")
    print("Check 'eval/samples/' and 'eval/visuals/' for results.")


main()