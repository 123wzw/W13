import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from model import CNN1D
from data import generate_synthetic_data, AudioDataset, add_noise, calculate_snr


def parse_args():
    parser = argparse.ArgumentParser(description='Train 1D-CNN for sonar echo classification')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of synthetic samples')
    parser.add_argument('--duration', type=float, default=1.0, help='Audio duration in seconds')
    parser.add_argument('--sr', type=int, default=16000, help='Sample rate')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--use_augment', action='store_true', default=True, help='Use data augmentation during training')
    parser.add_argument('--snr_min', type=float, default=-5, help='Minimum SNR for noise augmentation (dB)')
    parser.add_argument('--snr_max', type=float, default=20, help='Maximum SNR for noise augmentation (dB)')
    parser.add_argument('--augment_prob', type=float, default=0.7, help='Probability of applying augmentation')
    return parser.parse_args()


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for waveforms, labels in dataloader:
        waveforms = waveforms.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(waveforms)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * waveforms.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for waveforms, labels in dataloader:
            waveforms = waveforms.to(device)
            labels = labels.to(device)

            outputs = model(waveforms)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * waveforms.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc, all_preds, all_labels


def evaluate_noise_robustness(model, waveforms, labels, snr_levels, device, batch_size=32):
    model.eval()
    results = {}

    for snr in snr_levels:
        noisy_waveforms = np.array([add_noise(w, snr) for w in waveforms])
        dataset = AudioDataset(noisy_waveforms, labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch_waveforms, batch_labels in dataloader:
                batch_waveforms = batch_waveforms.to(device)
                outputs = model(batch_waveforms)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_labels.numpy())

        acc = accuracy_score(all_labels, all_preds)
        results[snr] = acc
        print(f"SNR {snr:>3} dB: Accuracy = {acc:.4f}")

    return results


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    if args.use_augment:
        print(f"Data augmentation enabled with SNR range [{args.snr_min}, {args.snr_max}] dB")
        print(f"Augmentation probability: {args.augment_prob}")
    else:
        print("Data augmentation disabled")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("\nGenerating synthetic data...")
    waveforms, labels, class_names = generate_synthetic_data(
        num_samples=args.num_samples,
        sr=args.sr,
        duration=args.duration
    )
    print(f"Generated {len(waveforms)} samples")
    print(f"Class distribution: {np.bincount(labels)}")

    train_size = int(0.7 * len(waveforms))
    val_size = int(0.15 * len(waveforms))
    test_size = len(waveforms) - train_size - val_size

    indices = np.random.permutation(len(waveforms))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    train_waveforms, train_labels = waveforms[train_indices], labels[train_indices]
    val_waveforms, val_labels = waveforms[val_indices], labels[val_indices]
    test_waveforms, test_labels = waveforms[test_indices], labels[test_indices]

    snr_range = (args.snr_min, args.snr_max)
    train_dataset = AudioDataset(
        train_waveforms, train_labels,
        augment=args.use_augment,
        sr=args.sr,
        snr_range=snr_range
    )
    val_dataset = AudioDataset(val_waveforms, val_labels, augment=False)
    test_dataset = AudioDataset(test_waveforms, test_labels, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Train size: {train_size}, Val size: {val_size}, Test size: {test_size}")

    input_length = int(args.sr * args.duration)
    model = CNN1D(num_classes=3, input_length=input_length).to(device)
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    best_val_acc = 0.0
    best_model_path = os.path.join(args.checkpoint_dir, 'best_model.pth')

    print("\nStarting training...")
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with val acc: {best_val_acc:.4f}")

    print("\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    print("\nLoading best model for testing...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loss, test_acc, test_preds, test_labels = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=class_names))

    print("\nConfusion Matrix:")
    print(confusion_matrix(test_labels, test_preds))

    print("\n" + "=" * 60)
    print("噪声鲁棒性评估 (Noise Robustness Evaluation)")
    print("=" * 60)
    snr_levels = [20, 15, 10, 5, 0, -5, -10]
    robustness_results = evaluate_noise_robustness(
        model, test_waveforms, test_labels, snr_levels, device, args.batch_size
    )

    print("\nRobustness Summary:")
    for snr, acc in robustness_results.items():
        marker = " ⚠️" if snr < 5 and acc < 0.7 else ""
        print(f"  SNR {snr:>3} dB: {acc:.4f}{marker}")

    print(f"\nModel saved to: {best_model_path}")


if __name__ == '__main__':
    main()
