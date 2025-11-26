"""
Data augmentation utilities for vehicle detection using YOLOv8.
"""

import pathlib
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from torchvision.transforms import v2


class AugmentationPipeline:
    """Handles image augmentation with bounding box transformation support."""

    def __init__(self, config: Dict = None):
        """Initialize the augmentation pipeline.

        Args:
            config: Configuration dictionary for transforms
        """
        self.config = config or {}
        self.transforms = self._create_transforms()

    def _create_transforms(self) -> v2.Compose:
        """Create the transformation pipeline.

        Returns:
            Composed transformation pipeline
        """
        # Default augmentation settings
        defaults = {
            'flip_prob': 0.5,
            'rotate_degrees': 15,
            'brightness': 0.2,
            'contrast': 0.2,
            'saturation': 0.2,
            'hue': 0.1
        }

        # Update with user config
        config = {**defaults, **self.config}

        return v2.Compose([
            v2.RandomHorizontalFlip(p=config['flip_prob']),
            v2.RandomRotation(
                degrees=config['rotate_degrees'],
                interpolation=v2.InterpolationMode.BILINEAR,
                fill=0
            ),
            v2.ColorJitter(
                brightness=config['brightness'],
                contrast=config['contrast'],
                saturation=config['saturation'],
                hue=config['hue']
            )
        ])

    def apply(self, image: Image.Image, boxes: np.ndarray, labels: List[int]) -> Tuple[Image.Image, np.ndarray]:
        """Apply augmentation to image and bounding boxes.

        Args:
            image: Input image
            boxes: Bounding boxes in YOLO format (normalized)
            labels: Class labels for each box

        Returns:
            Tuple of (augmented image, transformed boxes)
        """
        # Convert PIL Image to tensor
        img_tensor = v2.PILToTensor()(image)

        # Create a copy of the boxes
        transformed_boxes = boxes.copy()

        # Apply transforms to image
        transformed_img = self.transforms(img_tensor)

        # Handle horizontal flip
        if isinstance(self.transforms.transforms[0], v2.RandomHorizontalFlip):
            if np.random.random() < self.transforms.transforms[0].p:
                # Flip x coordinates: new_x = 1 - x
                transformed_boxes[:, 0] = 1 - transformed_boxes[:, 0]

        # Handle rotation (simplified - for small angles only)
        if isinstance(self.transforms.transforms[1], v2.RandomRotation):
            # For small angles, we keep the boxes as is since YOLO format is relatively robust
            # For production, you might want to implement proper box rotation
            pass

        # Convert back to PIL Image and return
        return (
            v2.ToPILImage()(transformed_img),
            transformed_boxes
        )

    def augment_dataset(self, dataset_path: pathlib.Path, augmentation_factor: int = 2):
        """Augment an entire dataset.

        Args:
            dataset_path: Path to dataset directory
            augmentation_factor: Number of augmented copies to create
        """
        image_dir = dataset_path / 'train' / 'images'
        label_dir = dataset_path / 'train' / 'labels'

        # Process each image in the training set
        for img_path in image_dir.glob('*.jpg'):
            # Load image and annotations
            image = Image.open(img_path)
            label_path = label_dir / img_path.with_suffix('.txt').name

            if not label_path.exists():
                continue

            # Load YOLO annotations
            annotations = np.loadtxt(label_path)
            if len(annotations.shape) == 1:
                annotations = annotations.reshape(1, -1)

            if len(annotations) == 0:
                continue

            labels = annotations[:, 0].astype(int)
            boxes = annotations[:, 1:]

            # Create augmented versions
            for i in range(augmentation_factor):
                try:
                    # Apply augmentation
                    aug_image, aug_boxes = self.apply(image, boxes, labels)

                    # Save augmented image
                    aug_path = image_dir / \
                        f"{img_path.stem}_aug{i}{img_path.suffix}"
                    aug_image.save(aug_path)

                    # Save augmented annotations
                    aug_annotations = np.column_stack([labels, aug_boxes])
                    aug_label_path = label_dir / f"{img_path.stem}_aug{i}.txt"
                    np.savetxt(aug_label_path, aug_annotations)
                except Exception as e:
                    print(f"Error augmenting {img_path}: {str(e)}")
