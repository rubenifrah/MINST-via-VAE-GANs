import torch
import os
import argparse
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.models import inception_v3, Inception_V3_Weights
from prdc import compute_prdc
import torch_fidelity
from tqdm import tqdm
from PIL import Image
import torchvision.utils

# --- Dataset Classes ---


class ImageFolderDataset(Dataset):
    """
    Simple dataset to load images from a folder.
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.image_files = [
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.endswith((".png", ".jpg", ".jpeg"))
        ]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image


class MNISTWrapper(Dataset):
    """
    Wrapper for MNIST to return only 3-channel images.
    """

    def __init__(self, root, train, transform, download=True):
        self.mnist_dataset = datasets.MNIST(
            root=root, train=train, transform=transform, download=download
        )

    def __len__(self):
        return len(self.mnist_dataset)

    def __getitem__(self, idx):
        # This wrapper correctly returns ONLY the image
        image, _ = self.mnist_dataset[idx]
        return image


# --- Feature Extraction (for PRDC) ---


@torch.no_grad()
def get_inception_features(dataset, model, device, batch_size=64):
    """
    Calculates InceptionV3 features for a given dataset.
    """
    # Force num_workers=2 to avoid Colab warnings/crashes
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2)
    features_list = []

    print("Extracting InceptionV3 features (for PRDC)...")
    for batch in tqdm(loader):
        batch = batch.to(device)
        features = model(batch).detach().cpu().numpy()
        features_list.append(features)

    return np.concatenate(features_list, axis=0)


# --- Save Real Images (for torch-fidelity) ---


def save_real_images(data_dir, batch_size, train=False):
    """
    Saves the real MNIST dataset as PNGs to a directory.
    Using train=False to get the 10,000 test images.
    """
    real_images_dir = os.path.join(data_dir, "mnist_test_images")

    # Check if we've already done this
    if os.path.exists(real_images_dir) and len(os.listdir(real_images_dir)) == 10000:
        print(f"Real test images already saved in '{real_images_dir}'. Skipping save.")
        return real_images_dir

    print(f"Saving real MNIST test images to '{real_images_dir}'... This is a one-time setup.")
    os.makedirs(real_images_dir, exist_ok=True)

    # Simple ToTensor transform to save as 0-1 PNG
    save_transform = transforms.Compose([transforms.ToTensor()])

    real_dataset = datasets.MNIST(
        root=data_dir, train=train, transform=save_transform, download=True
    )

    real_loader = DataLoader(real_dataset, batch_size=batch_size, shuffle=False)

    idx = 0
    for images, _ in tqdm(real_loader, desc="Saving real images"):
        for i in range(images.shape[0]):
            save_path = os.path.join(real_images_dir, f"{idx}.png")
            torchvision.utils.save_image(images[i], save_path)
            idx += 1

    print(f"Saved {idx} real images.")
    return real_images_dir


# --- Main Execution ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate all metrics for generated images.")
    parser.add_argument(
        "--fake_dir", type=str, required=True, help="Directory of generated samples."
    )
    parser.add_argument(
        "--data_dir", type=str, default="data", help="Directory of real MNIST data."
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for feature extraction."
    )
    parser.add_argument("--k", type=int, default=5, help="Nearest neighbors (k) for PRDC.")
    parser.add_argument(
        "--metrics_batch_size", type=int, default=32, help="Batch size for torch-fidelity."
    )

    args = parser.parse_args()

    # --- Setup Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"Using device: {device}")

    # ==========================================================
    # 1. COMPUTE PRDC (Precision, Recall, Density, Coverage)
    # ==========================================================
    print("\n--- Calculating PRDC Metrics ---")

    # --- Setup InceptionV3 model for PRDC ---
    prdc_weights = Inception_V3_Weights.IMAGENET1K_V1
    prdc_model = inception_v3(weights=prdc_weights, transform_input=False)
    prdc_model.fc = torch.nn.Identity()
    prdc_model = prdc_model.to(device)
    prdc_model.eval()

    # --- Define PRDC Transforms (requires specific normalization) ---
    prdc_preprocess = transforms.Compose(
        [
            transforms.Resize(299),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # --- 1.1 Get Real Features (10k Test Set) ---
    print("Loading real data (10k test set)...")
    real_transform = transforms.Compose(
        [transforms.Lambda(lambda x: x.convert("RGB")), prdc_preprocess]  # Handle 1-channel MNIST
    )
    real_dataset = MNISTWrapper(
        root=args.data_dir, train=False, transform=real_transform, download=True  # Use 10k test set
    )
    real_features = get_inception_features(real_dataset, prdc_model, device, args.batch_size)
    print(f"Calculated {real_features.shape[0]} real features.")

    # --- 1.2 Get Fake Features ---
    print(f"Loading fake data from '{args.fake_dir}'...")
    fake_dataset = ImageFolderDataset(root_dir=args.fake_dir, transform=prdc_preprocess)
    fake_features = get_inception_features(fake_dataset, prdc_model, device, args.batch_size)
    print(f"Calculated {fake_features.shape[0]} fake features.")

    # --- 1.3 Compute PRDC ---
    print(f"Calculating PRDC metrics with k={args.k} (10k vs 10k)...")
    prdc_metrics = compute_prdc(
        real_features=real_features, fake_features=fake_features, nearest_k=args.k
    )

    # ==========================================================
    # 2. COMPUTE FID (using torch-fidelity)
    # ==========================================================
    print("\n--- Calculating FID Metric ---")

    # --- 2.1 Save Real Images (10k Test Set) for Fidelity ---
    # torch-fidelity is more robust when comparing two folders of PNGs.
    real_images_dir = save_real_images(args.data_dir, args.batch_size, train=False)

    print(f"Loading fake data from '{args.fake_dir}'...")
    print(f"Loading real data from '{real_images_dir}'...")

    fid_metrics = torch_fidelity.calculate_metrics(
        input1=args.fake_dir,
        input2=real_images_dir,
        input1_grayscale=True,  # Our fakes are grayscale
        input2_grayscale=True,  # Our real PNGs are grayscale
        cuda=use_cuda,
        batch_size=args.metrics_batch_size,
        dataloader_num_workers=0,  # Force 0 workers for stability
        fid=True,
        prc=False,  # We already got P&R from prdc
    )

    # ==========================================================
    # 3. FINAL REPORT
    # ==========================================================
    print("\n--- Evaluation Complete (All Metrics) ---")
    print(f"Metrics for generated images in: {args.fake_dir}")
    print(f"  Frechet Inception Distance (FID): {fid_metrics['frechet_inception_distance']:.4f}")
    print(f"  Precision (from PRDC): {prdc_metrics['precision']:.4f}")
    print(f"  Recall (from PRDC): {prdc_metrics['recall']:.4f}")
    print(f"  Density (from PRDC): {prdc_metrics['density']:.4f}")
    print(f"  Coverage (from PRDC): {prdc_metrics['coverage']:.4f}")
    print("-------------------------------------------\n")
