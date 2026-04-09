"""Training entrypoint for DA6401 Assignment 2.

Usage:
    # Train the classifier
    python train.py --task classification --data_dir ./data/pets --epochs 30

    # Train the localizer (uses pre-trained encoder from classifier.pth)
    python train.py --task localization --data_dir ./data/pets --epochs 30

    # Train the U-Net segmentation model
    python train.py --task segmentation --data_dir ./data/pets --epochs 30

    # Train all three in sequence
    python train.py --task all --data_dir ./data/pets --epochs 30

Checkpoints are saved to ./checkpoints/<task>.pth
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from data.pets_dataset import OxfordIIITPetDataset
from models.vgg11 import VGG11
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet
from losses.iou_loss import IoULoss


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def get_device():
    """Return GPU if available, else CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def save_checkpoint(model, path, epoch, best_metric):
    """Save checkpoint in the required submission format.

    Saves {"state_dict", "epoch", "best_metric"} as recommended by
    checkpoints/checkpoints.md.
    """
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
        },
        path,
    )
    print("Saved checkpoint to " + path)


def _load_encoder_weights(model, clf_ckpt):
    """Load encoder weights from a classifier checkpoint into model.encoder."""
    if not os.path.exists(clf_ckpt):
        return
    print("Loading pre-trained encoder from " + clf_ckpt)
    raw = torch.load(clf_ckpt, map_location="cpu")
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    encoder_state = {k[len("encoder."):]: v for k, v in raw.items() if k.startswith("encoder.")}
    model.encoder.load_state_dict(encoder_state)
    print("Encoder weights loaded from classifier checkpoint.")


def compute_accuracy(logits, labels):
    """Top-1 accuracy."""
    preds = logits.argmax(dim=1)
    correct = (preds == labels).sum().item()
    return correct / len(labels)


def compute_iou_scores(pred_boxes, target_boxes):
    """Mean IoU for a batch of cxcywh boxes, using IoULoss as the single source of truth."""
    iou_fn = IoULoss(reduction="none")
    return (1.0 - iou_fn(pred_boxes, target_boxes)).mean().item()


def dice_score(pred_masks, target_masks, num_classes=3, eps=1e-6):
    """Mean Dice score across classes."""
    pred_labels = pred_masks.argmax(dim=1)   # [B, H, W]
    dice_sum = 0.0
    for c in range(num_classes):
        pred_c   = (pred_labels == c).float()
        target_c = (target_masks == c).float()
        intersection = (pred_c * target_c).sum()
        dice_sum += (2 * intersection + eps) / (pred_c.sum() + target_c.sum() + eps)
    return (dice_sum / num_classes).item()


# -------------------------------------------------------------------------
# Classification training
# -------------------------------------------------------------------------

def train_classifier(args):
    print("\n" + "="*60)
    print("TASK: Classification (VGG11)")
    print("="*60)

    device = get_device()

    # dataset
    train_dataset = OxfordIIITPetDataset(
        root_dir=args.data_dir,
        split="train",
        task="classification",
        download=args.download,
    )
    val_dataset = OxfordIIITPetDataset(
        root_dir=args.data_dir,
        split="val",
        task="classification",
        download=False,
    )

    # --- class-imbalance handling ---
    # Count how many training samples exist per class
    train_labels = [s["class_id"] for s in train_dataset.samples]
    class_counts = torch.zeros(37)
    for lbl in train_labels:
        class_counts[lbl] += 1

    # Weight each class inversely proportional to its frequency
    class_weights = 1.0 / class_counts.clamp(min=1)          # shape [37]
    sample_weights = class_weights[torch.tensor(train_labels)]  # shape [N]

    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # model
    model = VGG11(num_classes=37, dropout_p=args.dropout_p).to(device)

    # optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    # Weighted loss: rare classes incur higher penalty on misclassification
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_val_f1 = 0.0

    for epoch in range(1, args.epochs + 1):
        # ---- Training ----
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss   += loss.item() * images.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total   += images.size(0)

            if (batch_idx + 1) % 50 == 0:
                print("  Epoch {} [{}/{}]  loss={:.4f}".format(
                    epoch, batch_idx + 1, len(train_loader), loss.item()
                ))

        scheduler.step()

        avg_train_loss = train_loss / train_total
        avg_train_acc  = train_correct / train_total

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_preds_all = []
        val_labels_all = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                loss   = criterion(logits, labels)
                preds  = logits.argmax(1)
                val_loss    += loss.item() * images.size(0)
                val_correct += (preds == labels).sum().item()
                val_total   += images.size(0)
                val_preds_all.append(preds.cpu())
                val_labels_all.append(labels.cpu())

        avg_val_loss = val_loss / val_total
        avg_val_acc  = val_correct / val_total

        all_preds  = torch.cat(val_preds_all).numpy()
        all_labels = torch.cat(val_labels_all).numpy()
        avg_val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        print("Epoch {:3d} | train_loss={:.4f}  train_acc={:.4f} | val_loss={:.4f}  val_acc={:.4f}  val_f1={:.4f}".format(
            epoch, avg_train_loss, avg_train_acc, avg_val_loss, avg_val_acc, avg_val_f1
        ))

        # save best model based on macro F1
        if avg_val_f1 > best_val_f1:
            best_val_f1 = avg_val_f1
            save_checkpoint(
                model,
                os.path.join(args.checkpoint_dir, "classifier.pth"),
                epoch=epoch,
                best_metric=best_val_f1,
            )

    print("Best validation macro-F1: {:.4f}".format(best_val_f1))


# -------------------------------------------------------------------------
# Localization training
# -------------------------------------------------------------------------

def train_localizer(args):
    print("\n" + "="*60)
    print("TASK: Localization (VGG11Localizer)")
    print("="*60)

    device = get_device()

    # dataset
    train_dataset = OxfordIIITPetDataset(
        root_dir=args.data_dir,
        split="train",
        task="localization",
        download=args.download,
    )
    val_dataset = OxfordIIITPetDataset(
        root_dir=args.data_dir,
        split="val",
        task="localization",
        download=False,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # model
    model = VGG11Localizer(dropout_p=args.dropout_p).to(device)

    clf_ckpt = os.path.join(args.checkpoint_dir, "classifier.pth")
    _load_encoder_weights(model, clf_ckpt)

    # Frozen encoder: keeps the shared backbone identical to the classifier's
    # so MultiTaskPerceptionModel can load a single consistent encoder from
    # classifier.pth and pair it with any task head.
    for param in model.encoder.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(
        model.regression_head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    mse_criterion = nn.MSELoss()
    iou_criterion = IoULoss(reduction="mean")

    best_val_iou = 0.0

    for epoch in range(1, args.epochs + 1):
        # ---- Training ----
        model.train()
        train_loss = 0.0
        train_total = 0

        for batch_idx, (images, bboxes) in enumerate(train_loader):
            images = images.to(device)
            bboxes = bboxes.to(device)

            optimizer.zero_grad()
            pred_boxes = model(images)

            mse_loss = mse_criterion(pred_boxes, bboxes)
            iou_loss = iou_criterion(pred_boxes, bboxes)
            loss = mse_loss + iou_loss

            loss.backward()
            optimizer.step()

            train_loss  += loss.item() * images.size(0)
            train_total += images.size(0)

            if (batch_idx + 1) % 50 == 0:
                print("  Epoch {} [{}/{}]  loss={:.4f} (mse={:.4f} iou={:.4f})".format(
                    epoch, batch_idx + 1, len(train_loader),
                    loss.item(), mse_loss.item(), iou_loss.item()
                ))

        scheduler.step()
        avg_train_loss = train_loss / train_total

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        val_iou  = 0.0
        val_total = 0

        with torch.no_grad():
            for images, bboxes in val_loader:
                images = images.to(device)
                bboxes = bboxes.to(device)
                pred_boxes = model(images)

                mse_loss = mse_criterion(pred_boxes, bboxes)
                iou_loss = iou_criterion(pred_boxes, bboxes)
                loss = mse_loss + iou_loss

                val_loss  += loss.item() * images.size(0)
                val_iou   += compute_iou_scores(pred_boxes, bboxes) * images.size(0)
                val_total += images.size(0)

        avg_val_loss = val_loss / val_total
        avg_val_iou  = val_iou  / val_total

        print("Epoch {:3d} | train_loss={:.4f} | val_loss={:.4f}  val_iou={:.4f}".format(
            epoch, avg_train_loss, avg_val_loss, avg_val_iou
        ))

        if avg_val_iou > best_val_iou:
            best_val_iou = avg_val_iou
            save_checkpoint(
                model,
                os.path.join(args.checkpoint_dir, "localizer.pth"),
                epoch=epoch,
                best_metric=best_val_iou,
            )

    print("Best validation IoU: {:.4f}".format(best_val_iou))


# -------------------------------------------------------------------------
# Segmentation training
# -------------------------------------------------------------------------

def train_segmentation(args):
    print("\n" + "="*60)
    print("TASK: Segmentation (VGG11UNet)")
    print("="*60)

    device = get_device()

    # dataset
    train_dataset = OxfordIIITPetDataset(
        root_dir=args.data_dir,
        split="train",
        task="segmentation",
        download=args.download,
    )
    val_dataset = OxfordIIITPetDataset(
        root_dir=args.data_dir,
        split="val",
        task="segmentation",
        download=False,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # model
    model = VGG11UNet(num_classes=3, dropout_p=args.dropout_p).to(device)

    clf_ckpt = os.path.join(args.checkpoint_dir, "classifier.pth")
    _load_encoder_weights(model, clf_ckpt)

    # Frozen encoder — same rationale as localization.
    for param in model.encoder.parameters():
        param.requires_grad = False

    decoder_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("encoder.")
    ]

    optimizer = torch.optim.Adam(
        decoder_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # CrossEntropyLoss is a good fit for multi-class segmentation.
    # It's pixel-wise cross entropy which penalizes incorrect class predictions
    # for every pixel equally, handling the 3 trimap classes well.
    criterion = nn.CrossEntropyLoss()

    best_val_dice = 0.0

    for epoch in range(1, args.epochs + 1):
        # ---- Training ----
        model.train()
        train_loss = 0.0
        train_total = 0

        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks  = masks.to(device)

            optimizer.zero_grad()
            logits = model(images)    # [B, 3, 224, 224]
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            train_loss  += loss.item() * images.size(0)
            train_total += images.size(0)

            if (batch_idx + 1) % 50 == 0:
                print("  Epoch {} [{}/{}]  loss={:.4f}".format(
                    epoch, batch_idx + 1, len(train_loader), loss.item()
                ))

        scheduler.step()
        avg_train_loss = train_loss / train_total

        # ---- Validation ----
        model.eval()
        val_loss  = 0.0
        val_dice  = 0.0
        val_total = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks  = masks.to(device)
                logits = model(images)
                loss   = criterion(logits, masks)

                val_loss  += loss.item() * images.size(0)
                val_dice  += dice_score(logits, masks) * images.size(0)
                val_total += images.size(0)

        avg_val_loss = val_loss  / val_total
        avg_val_dice = val_dice  / val_total

        print("Epoch {:3d} | train_loss={:.4f} | val_loss={:.4f}  val_dice={:.4f}".format(
            epoch, avg_train_loss, avg_val_loss, avg_val_dice
        ))

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            save_checkpoint(
                model,
                os.path.join(args.checkpoint_dir, "unet.pth"),
                epoch=epoch,
                best_metric=best_val_dice,
            )

    print("Best validation Dice: {:.4f}".format(best_val_dice))


# -------------------------------------------------------------------------
# Argument parsing
# -------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="DA6401 Assignment 2 - Training")

    parser.add_argument(
        "--task",
        type=str,
        default="classification",
        choices=["classification", "localization", "segmentation", "all"],
        help="Which task to train.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/pets",
        help="Root directory of the Oxford-IIIT Pet dataset.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./checkpoints",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for training and validation.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="L2 weight decay for optimizer.",
    )
    parser.add_argument(
        "--dropout_p",
        type=float,
        default=0.5,
        help="Dropout probability for model heads.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the dataset if it is not already present.",
    )

    return parser.parse_args()


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    if args.task == "classification":
        train_classifier(args)

    elif args.task == "localization":
        train_localizer(args)

    elif args.task == "segmentation":
        train_segmentation(args)

    else:  # "all" - train all three in the right order
        # 1. classifier first (its encoder is reused by the other two)
        train_classifier(args)
        # 2. localizer (loads encoder from classifier.pth)
        train_localizer(args)
        # 3. segmentation (loads encoder from classifier.pth)
        train_segmentation(args)
