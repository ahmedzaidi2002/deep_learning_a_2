"""Dataset skeleton for Oxford-IIIT Pet.

Supports three tasks: classification, localization, segmentation.

Dataset folder structure expected:
    root_dir/
        images/          <- JPEG images   (downloaded)
        annotations/
            list.txt     <- class labels
            xmls/        <- bounding box XML files (PASCAL VOC format)
            trimaps/     <- segmentation mask PNG files (1=fg, 2=bg, 3=boundary)
"""

import os
import random
import xml.etree.ElementTree as ET

import numpy as np
import albumentations as A
import torch
from torch.utils.data import Dataset


# ImageNet normalization constants (VGG11 paper uses ImageNet-pretrained weights)
_IMG_MEAN = [0.485, 0.456, 0.406]
_IMG_STD  = [0.229, 0.224, 0.225]


def _download_dataset(root_dir):
    """Download and extract the Oxford-IIIT Pet dataset if not already present."""
    import urllib.request
    import tarfile

    images_dir     = os.path.join(root_dir, "images")
    annotations_dir = os.path.join(root_dir, "annotations")

    if not os.path.exists(images_dir):
        print("Downloading Oxford-IIIT Pet images (this might take a while)...")
        url  = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
        dest = os.path.join(root_dir, "images.tar.gz")
        urllib.request.urlretrieve(url, dest)
        print("Extracting images...")
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(root_dir)
        os.remove(dest)
        print("Images ready!")

    if not os.path.exists(annotations_dir):
        print("Downloading Oxford-IIIT Pet annotations...")
        url  = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"
        dest = os.path.join(root_dir, "annotations.tar.gz")
        urllib.request.urlretrieve(url, dest)
        print("Extracting annotations...")
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(root_dir)
        os.remove(dest)
        print("Annotations ready!")


def _parse_list_txt(list_txt_path):
    """Parse annotations/list.txt and return a list of dicts with image_name and class_id."""
    samples = []
    with open(list_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            # skip comment lines and empty lines
            if line.startswith("#") or not line:
                continue
            parts = line.split()
            img_name = parts[0]
            class_id = int(parts[1]) - 1   # convert 1-indexed to 0-indexed
            samples.append({"image_name": img_name, "class_id": class_id})
    return samples


def _parse_xml_bbox(xml_path):
    """Parse a PASCAL VOC XML file and return (xmin, ymin, xmax, ymax)."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        bndbox = root.find(".//bndbox")
        if bndbox is None:
            return None
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        return [xmin, ymin, xmax, ymax]
    except Exception:
        return None


def _load_image(img_path):
    """Load a JPEG image as a uint8 numpy array [H, W, 3]."""
    from PIL import Image
    img = Image.open(img_path).convert("RGB")
    return np.array(img)


def _make_train_transform_cls():
    """Training augmentation for classification."""
    return A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.6, 1.0), ratio=(0.75, 1.33), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.6),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, border_mode=0, p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.CoarseDropout(max_holes=8, max_height=24, max_width=24, p=0.3),
        A.Normalize(mean=_IMG_MEAN, std=_IMG_STD),
    ])


def _make_val_transform():
    """Validation/test transform: resize to 224 + normalize (image only)."""
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=_IMG_MEAN, std=_IMG_STD),
    ])


def _make_train_transform_loc():
    """Training augmentation for localization (bbox-aware via BboxParams).

    CoarseDropout is omitted — erasing pixels near the bbox target would
    produce contradictory supervision signals.  min_visibility=0.2 in
    BboxParams drops boxes cropped to <20 % area; the loader falls back
    to a neighbour sample in that case.
    """
    return A.Compose(
        [
            A.RandomResizedCrop(size=(224, 224), scale=(0.7, 1.0), ratio=(0.85, 1.15), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, border_mode=0, p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.Normalize(mean=_IMG_MEAN, std=_IMG_STD),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["bbox_labels"],
            min_visibility=0.2,
        ),
    )


def _make_val_transform_loc():
    """Validation transform for localization (image + bounding box)."""
    return A.Compose(
        [
            A.Resize(224, 224),
            A.Normalize(mean=_IMG_MEAN, std=_IMG_STD),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["bbox_labels"]),
    )


def _make_train_transform_seg():
    """Training augmentation for segmentation (mask-aware).

    CoarseDropout is omitted — occluding image pixels while keeping the
    mask label intact would give the model contradictory signal.
    """
    return A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.6, 1.0), ratio=(0.75, 1.33), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, border_mode=0, p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.Normalize(mean=_IMG_MEAN, std=_IMG_STD),
    ])




def _img_to_tensor(img_np):
    """Convert HWC float32 numpy image to CHW torch float tensor."""
    return torch.from_numpy(np.transpose(img_np, (2, 0, 1))).float()


class OxfordIIITPetDataset(Dataset):
    """Oxford-IIIT Pet multi-task dataset loader.

    Args:
        root_dir   : root directory where the dataset lives (or will be downloaded).
        split      : "train" or "val".
        task       : "classification", "localization", or "segmentation".
        transform  : optional albumentations Compose transform (uses sensible defaults
                     if not provided). For localization pass one with BboxParams.
        download   : if True, download the dataset automatically.
        val_split  : fraction of data to use for validation (default 0.2).
        random_seed: seed for the reproducible train/val split.
    """

    def __init__(
        self,
        root_dir,
        split="train",
        task="classification",
        transform=None,
        download=False,
        val_split=0.2,
        random_seed=42,
    ):
        super(OxfordIIITPetDataset, self).__init__()

        self.root_dir = root_dir
        self.split = split
        self.task = task

        # download the dataset if asked and it's not there yet
        if download:
            _download_dataset(root_dir)

        # parse the annotations
        list_txt_path = os.path.join(root_dir, "annotations", "list.txt")
        all_samples = _parse_list_txt(list_txt_path)

        # attach annotation file paths and filter out samples with missing files
        filtered_samples = []
        for sample in all_samples:
            img_name = sample["image_name"]

            img_path = os.path.join(root_dir, "images", img_name + ".jpg")
            if not os.path.exists(img_path):
                continue  # skip if image file is missing

            sample["img_path"] = img_path

            if task == "localization":
                xml_path = os.path.join(root_dir, "annotations", "xmls", img_name + ".xml")
                if not os.path.exists(xml_path):
                    continue   # localization needs a bbox annotation
                sample["xml_path"] = xml_path

            elif task == "segmentation":
                mask_path = os.path.join(root_dir, "annotations", "trimaps", img_name + ".png")
                if not os.path.exists(mask_path):
                    continue   # segmentation needs a trimap
                sample["mask_path"] = mask_path

            filtered_samples.append(sample)

        # reproducible train/val split
        random.seed(random_seed)
        random.shuffle(filtered_samples)

        split_idx = int(len(filtered_samples) * (1.0 - val_split))
        if split == "train":
            self.samples = filtered_samples[:split_idx]
        elif split == "val":
            self.samples = filtered_samples[split_idx:]
        else:
            # "all" - return everything (useful for debugging)
            self.samples = filtered_samples

        # Build the transform once here so __getitem__ doesn't reconstruct
        # A.Compose (non-trivial object) on every sample access.
        if transform is not None:
            self._transform = transform
        elif task == "classification":
            self._transform = _make_train_transform_cls() if split == "train" else _make_val_transform()
        elif task == "localization":
            self._transform = _make_train_transform_loc() if split == "train" else _make_val_transform_loc()
        elif task == "segmentation":
            self._transform = _make_train_transform_seg() if split == "train" else _make_val_transform()
        else:
            self._transform = None

        print(
            "OxfordIIITPetDataset | task={} split={} | {} samples".format(
                task, split, len(self.samples)
            )
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_np = _load_image(sample["img_path"])

        # ---- Classification ----
        if self.task == "classification":
            result = self._transform(image=img_np)
            img_tensor = _img_to_tensor(result["image"])
            label = torch.tensor(sample["class_id"], dtype=torch.long)
            return img_tensor, label

        # ---- Localization ----
        elif self.task == "localization":
            raw_bbox = _parse_xml_bbox(sample["xml_path"])
            if raw_bbox is None:
                # fall back to a neighboring sample if annotation is broken
                return self.__getitem__((idx + 1) % len(self.samples))

            # clip bbox to valid image bounds before passing to transform
            h, w = img_np.shape[:2]
            xmin = max(0.0, min(raw_bbox[0], w))
            ymin = max(0.0, min(raw_bbox[1], h))
            xmax = max(0.0, min(raw_bbox[2], w))
            ymax = max(0.0, min(raw_bbox[3], h))

            # if bbox is degenerate after clipping, skip
            if xmax <= xmin or ymax <= ymin:
                return self.__getitem__((idx + 1) % len(self.samples))

            result = self._transform(
                image=img_np,
                bboxes=[[xmin, ymin, xmax, ymax]],
                bbox_labels=[0],
            )
            img_tensor = _img_to_tensor(result["image"])

            if len(result["bboxes"]) == 0:
                # bbox was dropped by augmentation; fall back to neighbour
                return self.__getitem__((idx + 1) % len(self.samples))

            tx_xmin, tx_ymin, tx_xmax, tx_ymax = result["bboxes"][0]
            x_center = (tx_xmin + tx_xmax) / 2.0
            y_center = (tx_ymin + tx_ymax) / 2.0
            width    = tx_xmax - tx_xmin
            height   = tx_ymax - tx_ymin

            bbox_tensor = torch.tensor(
                [x_center, y_center, width, height], dtype=torch.float32
            )
            return img_tensor, bbox_tensor

        # ---- Segmentation ----
        elif self.task == "segmentation":
            from PIL import Image as PILImage
            mask_np = np.array(PILImage.open(sample["mask_path"]))

            # trimap values: 1=foreground, 2=background, 3=boundary
            # convert to 0-indexed class labels: 0, 1, 2
            mask_np = (mask_np.astype(np.int64)) - 1

            result = self._transform(image=img_np, mask=mask_np)
            img_tensor  = _img_to_tensor(result["image"])
            mask_tensor = torch.from_numpy(result["mask"]).long()

            return img_tensor, mask_tensor

        else:
            raise ValueError("Unknown task: " + str(self.task))
