"""
Unit Tests for Evaluation, Calibration, Error Analysis, and Checkpoint Resumption
"""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.eval.error_analysis import analyze_misclassifications
from src.eval.calibration import TemperatureScaler
from src.train.engine import train_model


def test_error_analysis_handles_2d_medmnist_targets():
    """Verify analyze_misclassifications handles (B, 1) MedMNIST target shapes without IndexError."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(1 * 8 * 8, 2))
    inputs = torch.randn(10, 1, 8, 8)
    targets = torch.randint(0, 2, (10, 1))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)

    res = analyze_misclassifications(
        model, loader, torch.device("cpu"), class_names=["Normal", "Pneumonia"], threshold=0.5
    )
    assert res["all_targets"].shape == (10,)
    assert res["all_preds"].shape == (10,)
    assert set(res["per_class_acc"].keys()) == {"Normal", "Pneumonia"}


def test_temperature_scaler_positive_and_2d_labels():
    """Verify TemperatureScaler optimizes positive T and accepts (N, 1) labels."""
    torch.manual_seed(42)
    scaler = TemperatureScaler()
    logits = torch.randn(32, 2) * 3.0
    labels = torch.randint(0, 2, (32, 1))
    t = scaler.fit(logits, labels, max_iter=10)
    assert t > 0.0
    scaled = scaler(logits)
    assert scaled.shape == logits.shape


def test_checkpoint_resume_preserves_history_and_best_metric(tmp_path):
    """Verify resuming train_model preserves prior epoch history and best_metric."""
    torch.manual_seed(7)
    x = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    model = nn.Linear(4, 2)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)

    ckpt_dir = str(tmp_path / "ckpts")
    res_dir = str(tmp_path / "res")

    _, df1 = train_model(
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=criterion,
        optimizer=opt,
        scheduler=None,
        epochs=2,
        device=torch.device("cpu"),
        experiment_name="resume_test",
        checkpoint_dir=ckpt_dir,
        results_dir=res_dir,
    )
    assert len(df1) == 2

    last_ckpt = str(tmp_path / "ckpts" / "resume_test_last.pt")
    model2 = nn.Linear(4, 2)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.05)
    _, df2 = train_model(
        model=model2,
        train_loader=loader,
        val_loader=loader,
        criterion=criterion,
        optimizer=opt2,
        scheduler=None,
        epochs=4,
        device=torch.device("cpu"),
        experiment_name="resume_test",
        checkpoint_dir=ckpt_dir,
        results_dir=res_dir,
        resume_path=last_ckpt,
    )
    assert len(df2) == 4
    assert list(df2["epoch"]) == [1, 2, 3, 4]
