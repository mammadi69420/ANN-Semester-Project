"""
Owner: Muhammad Wajahat (Data & Pipeline Lead)
Module: cifar
Reference: Huang et al. (CVPR 2017) CIFAR-10 Experimental Protocol

Dataset Setup:
    - CIFAR-10+ dataset: 60,000 images (32x32 RGB) in 10 classes.
    - Official train set: 50,000 images -> Split into 45,000 train / 5,000 validation (seed=42).
    - Official test set: 10,000 images.
    - Normalization: Per-channel mean and std computed STRICTLY on the 45,000 training split
      to guarantee ZERO data leakage into validation or testing.
      Values for that split: mean=[0.4917, 0.4823, 0.4467], std=[0.2471, 0.2435, 0.2616]
      (CIFAR10_TRAIN_MEAN / CIFAR10_TRAIN_STD below).
    - Data Augmentation (CIFAR-10+):
      * Random crop with 4-pixel reflection/zero padding (size 32x32)
      * Random horizontal flip (p=0.5)
"""

import os
from typing import Tuple, Dict, Optional, List, Any
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from PIL import Image

# CIFAR-10 class labels
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Per-channel statistics of the 45,000-image training split (seed 42, 5,000 images held out for
# validation), exactly as compute_cifar10_train_stats() returns them. They are stored so that a run
# does not have to recompute them; tests/test_data.py recomputes them when CIFAR-10 is on disk.
# The widely copied [0.4914, 0.4822, 0.4465] / [0.2470, 0.2435, 0.2616] are the statistics of all
# 50,000 training images, which would include our 5,000 validation images.
CIFAR10_TRAIN_MEAN = [0.4917, 0.4823, 0.4467]
CIFAR10_TRAIN_STD = [0.2471, 0.2435, 0.2616]


class SyntheticCIFAR10Dataset(Dataset):
    """
    Synthetic fast dataset for unit tests and local smoke testing without requiring
    a 160MB external download on offline/restricted test runners.
    """

    def __init__(self, num_samples: int = 128, split: str = "train", transform=None) -> None:
        self.num_samples = num_samples
        self.split = split
        self.transform = transform
        rng = np.random.RandomState(42 if split == "train" else 100)
        self.data = rng.uniform(0, 255, size=(num_samples, 32, 32, 3)).astype(np.uint8)
        self.targets = rng.randint(0, 10, size=(num_samples,)).tolist()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        img = self.data[index]
        target = self.targets[index]
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, target


class TransformedSubset(Dataset):
    """
    Subsets a dataset while dynamically applying split-specific transforms.
    This guarantees that the 45,000 train split receives data augmentation,
    while the 5,000 validation split receives deterministic evaluation transforms.
    """

    def __init__(self, subset: Subset, transform=None) -> None:
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index: int):
        img, target = self.subset[index]
        if self.transform is not None:
            if not isinstance(img, torch.Tensor) and not hasattr(img, "size"):
                img = transforms.functional.to_pil_image(img)
            img = self.transform(img)
        return img, target

    def __len__(self) -> int:
        return len(self.subset)


def compute_cifar10_train_stats(
    data_dir: str = "./data_cache",
    seed: int = 42,
    val_size: int = 5000,
) -> Tuple[List[float], List[float]]:
    """
    Computes per-channel mean and standard deviation strictly over the 45,000 train split.
    Guarantees no data leakage from validation or test sets.
    """
    try:
        raw_dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )

        total_len = len(raw_dataset)
        train_size = total_len - val_size

        generator = torch.Generator().manual_seed(seed)
        train_indices, _ = torch.utils.data.random_split(
            range(total_len), [train_size, val_size], generator=generator
        )

        channels_sum = torch.zeros(3, dtype=torch.float64)
        channels_squared_sum = torch.zeros(3, dtype=torch.float64)
        total_pixels = 0

        loader = DataLoader(
            Subset(raw_dataset, train_indices.indices),
            batch_size=512,
            shuffle=False,
            num_workers=0,
        )

        for data, _ in loader:
            data64 = data.to(dtype=torch.float64)
            b, _, h, w = data64.shape
            pixels = b * h * w
            channels_sum += data64.sum(dim=[0, 2, 3])
            channels_squared_sum += (data64 ** 2).sum(dim=[0, 2, 3])
            total_pixels += pixels

        mean = channels_sum / total_pixels
        std = (channels_squared_sum / total_pixels - mean ** 2).clamp(min=0.0) ** 0.5

        mean_list = [float(round(m.item(), 4)) for m in mean]
        std_list = [float(round(s.item(), 4)) for s in std]
        return mean_list, std_list
    except Exception as e:
        print(f"[CIFAR Data] Note: Using the stored training-split stats ({e}).")
        return list(CIFAR10_TRAIN_MEAN), list(CIFAR10_TRAIN_STD)


def get_cifar10_dataloaders(
    data_dir: str = "./data_cache",
    batch_size: int = 64,
    val_size: int = 5000,
    seed: int = 42,
    smoke: bool = False,
    smoke_samples: int = 128,
    num_workers: int = 0,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    compute_stats: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Constructs train, validation, and test DataLoaders for CIFAR-10.
    In smoke mode or when offline, utilizes synthetic subsets for fast testing without blocking.
    """
    if mean is None or std is None:
        # The stored constants describe one specific split. Any other seed or hold-out size is a
        # different training set, so its statistics are computed instead of assumed.
        stored_split = seed == 42 and val_size == 5000
        if not smoke and (compute_stats or not stored_split):
            mean, std = compute_cifar10_train_stats(data_dir=data_dir, seed=seed, val_size=val_size)
        else:
            mean = list(CIFAR10_TRAIN_MEAN)
            std = list(CIFAR10_TRAIN_STD)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Load CIFAR-10 dataset (download if needed)
    try:
        cifar_dir = os.path.join(data_dir, "cifar-10-batches-py")
        if smoke and not os.path.exists(cifar_dir):
            raise FileNotFoundError("CIFAR-10 not cached locally; using synthetic for smoke mode.")

        raw_train = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True)
        test_dataset_raw = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True)

        total_train = len(raw_train)
        train_count = total_train - val_size
        generator = torch.Generator().manual_seed(seed)
        train_indices, val_indices = torch.utils.data.random_split(
            range(total_train), [train_count, val_size], generator=generator
        )

        if smoke:
            # Use small slice of real CIFAR-10 data for smoke testing
            train_idx = list(train_indices.indices[:smoke_samples])
            val_idx = list(val_indices.indices[:min(64, smoke_samples)])
            test_idx = list(range(min(len(test_dataset_raw), min(64, smoke_samples))))
            train_set = TransformedSubset(Subset(raw_train, train_idx), transform=train_transform)
            val_set = TransformedSubset(Subset(raw_train, val_idx), transform=eval_transform)
            test_set = TransformedSubset(Subset(test_dataset_raw, test_idx), transform=eval_transform)
        else:
            train_set = TransformedSubset(Subset(raw_train, train_indices.indices), transform=train_transform)
            val_set = TransformedSubset(Subset(raw_train, val_indices.indices), transform=eval_transform)
            test_set = TransformedSubset(test_dataset_raw, transform=eval_transform)
    except Exception as e:
        # Synthetic data is only acceptable for smoke tests. A real run must never train on it
        # silently and then report the numbers as CIFAR-10 results.
        if not smoke:
            raise RuntimeError(
                f"CIFAR-10 could not be loaded from '{data_dir}' ({e}). Refusing to fall back to "
                "synthetic data outside --smoke mode."
            ) from e
        print(f"[CIFAR Data] Note: Falling back to synthetic dataset ({e}).")
        train_set = SyntheticCIFAR10Dataset(num_samples=smoke_samples if smoke else 500, split="train", transform=train_transform)
        val_set = SyntheticCIFAR10Dataset(num_samples=min(64, smoke_samples), split="val", transform=eval_transform)
        test_set = SyntheticCIFAR10Dataset(num_samples=min(64, smoke_samples), split="test", transform=eval_transform)

    # Only the augmented train split benefits from worker processes; the eval splits are
    # a plain ToTensor+Normalize and stay in the main process. persistent_workers keeps the
    # workers alive between epochs (process start-up is expensive on Windows).
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # Peek at one batch for the shape/dtype checklist using a worker-free loader, so the
    # shuffled order of the real train_loader is not consumed before training starts.
    sample_batch, sample_targets = next(iter(DataLoader(train_set, batch_size=batch_size, shuffle=False)))
    print(f"[CIFAR Data] Batch Shape: {sample_batch.shape}, Dtype: {sample_batch.dtype}")
    print(f"[CIFAR Data] Targets Shape: {sample_targets.shape}, Dtype: {sample_targets.dtype}")
    print(f"[CIFAR Data] Splits -> Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

    metadata = {
        "dataset": "CIFAR-10",
        "train_size": len(train_set),
        "val_size": len(val_set),
        "test_size": len(test_set),
        "num_classes": 10,
        "classes": CIFAR10_CLASSES,
        "in_channels": 3,
        "mean": mean,
        "std": std,
        "batch_shape": tuple(sample_batch.shape),
    }

    return train_loader, val_loader, test_loader, metadata


def plot_cifar_sample_grid(
    dataloader: DataLoader,
    save_path: str = "results/cifar_sample_grid.png",
    num_images: int = 16,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> None:
    """Plots and saves a grid of CIFAR-10 images with their class labels."""
    images, labels = next(iter(dataloader))
    images = images[:num_images]
    labels = labels[:num_images]

    mean_vals = mean if mean is not None else CIFAR10_TRAIN_MEAN
    std_vals = std if std is not None else CIFAR10_TRAIN_STD
    mean_t = torch.tensor(mean_vals).view(3, 1, 1)
    std_t = torch.tensor(std_vals).view(3, 1, 1)
    unnorm_images = images.cpu() * std_t + mean_t
    unnorm_images = torch.clamp(unnorm_images, 0.0, 1.0)

    n_cols = 4
    n_rows = max(1, int(np.ceil(len(unnorm_images) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8, 2 * n_rows))
    axes_flat = np.array(axes).reshape(-1)

    for i, ax in enumerate(axes_flat):
        if i < len(unnorm_images):
            img_np = unnorm_images[i].numpy().transpose((1, 2, 0))
            ax.imshow(img_np)
            label_idx = int(labels[i].item() if isinstance(labels[i], torch.Tensor) else labels[i])
            class_name = CIFAR10_CLASSES[label_idx] if 0 <= label_idx < len(CIFAR10_CLASSES) else str(label_idx)
            ax.set_title(class_name, fontsize=10)
        ax.axis("off")

    plt.suptitle("CIFAR-10 Train Samples (Augmented: Crop+Flip)", fontsize=13)
    plt.tight_layout()
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[CIFAR Data] Sample grid saved to {save_path}")


if __name__ == "__main__":
    t_l, v_l, te_l, meta = get_cifar10_dataloaders(smoke=True)
    plot_cifar_sample_grid(t_l)
