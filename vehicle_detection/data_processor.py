"""
Data processing utilities for vehicle detection using YOLOv8.
Handles annotation conversion and dataset preparation.
"""

import pathlib
import shutil
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple

import numpy as np
from PIL import Image


class DataProcessor:
    """Handles data preparation tasks for vehicle detection."""

    def __init__(self, base_path: pathlib.Path):
        """Initialize the data processor.

        Args:
            base_path: Base directory containing the dataset
        """
        self.base_path = pathlib.Path(base_path)
        self.classes = self._load_classes()
        self.class_to_id = {cls: idx for idx, cls in enumerate(self.classes)}

    def _load_classes(self) -> List[str]:
        """Load the list of vehicle classes.

        Returns:
            List of class names
        """
        return [
            "ambulance", "army vehicle", "auto rickshaw", "bicycle",
            "bus", "car", "garbage van", "human hauler", "minibus",
            "minivan", "motorbike", "pickup", "police car", "rickshaw",
            "scooter", "taxi", "three wheelers (CNG)", "truck", "van", "wheelbarrow"
        ]

    def convert_xml_to_yolo(self, xml_path: pathlib.Path) -> List[str]:
        """Convert XML annotations to YOLO format.

        Args:
            xml_path: Path to XML annotation file

        Returns:
            List of YOLO format annotations
        """
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Get image size
        size = root.find('size')
        width = float(size.find('width').text)
        height = float(size.find('height').text)

        # Process each object
        yolo_annotations = []
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in self.class_to_id:
                continue

            class_id = self.class_to_id[class_name]
            bbox = obj.find('bndbox')

            # Extract coordinates
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)

            # Convert to YOLO format
            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            bbox_width = (xmax - xmin) / width
            bbox_height = (ymax - ymin) / height

            # Format as YOLO string
            yolo_annotation = f"{class_id} {x_center} {y_center} {bbox_width} {bbox_height}"
            yolo_annotations.append(yolo_annotation)

        return yolo_annotations

    def setup_yolo_dataset(self, split_ratio: float = 0.8) -> pathlib.Path:
        """Set up the YOLO dataset structure.

        Args:
            split_ratio: Train/test split ratio

        Returns:
            Path to the dataset directory
        """
        # Create dataset directories
        dataset_path = self.base_path / "dataset"
        for split in ['train', 'val']:
            for subdir in ['images', 'labels']:
                (dataset_path / split / subdir).mkdir(parents=True, exist_ok=True)

        # Process all XML files
        xml_files = list(self.base_path.glob("*.xml"))
        np.random.shuffle(xml_files)

        # Split into train/val
        split_idx = int(len(xml_files) * split_ratio)
        train_files = xml_files[:split_idx]
        val_files = xml_files[split_idx:]

        # Process files
        for files, split in [(train_files, "train"), (val_files, "val")]:
            for xml_file in files:
                self._process_annotation_file(xml_file, split, dataset_path)

        # Create dataset YAML
        self._create_dataset_yaml(dataset_path)

        return dataset_path

    def _process_annotation_file(self, xml_path: pathlib.Path, split: str, dataset_path: pathlib.Path):
        """Process a single annotation file.

        Args:
            xml_path: Path to XML annotation file
            split: Dataset split ('train' or 'val')
            dataset_path: Base dataset directory
        """
        try:
            # Convert annotations
            yolo_annotations = self.convert_xml_to_yolo(xml_path)

            # Copy image
            img_path = xml_path.with_suffix('.jpg')
            if not img_path.exists():
                img_path = xml_path.with_suffix('.png')

            if img_path.exists():
                # Convert to RGB JPEG
                img = Image.open(img_path).convert('RGB')
                dest_img = dataset_path / split / \
                    "images" / f"{xml_path.stem}.jpg"
                img.save(dest_img, "JPEG")

                # Save YOLO annotations
                label_path = dataset_path / split / \
                    "labels" / f"{xml_path.stem}.txt"
                label_path.write_text('\n'.join(yolo_annotations))
        except Exception as e:
            print(f"Error processing {xml_path}: {str(e)}")

    def _create_dataset_yaml(self, dataset_path: pathlib.Path):
        """Create the dataset YAML file.

        Args:
            dataset_path: Base dataset directory
        """
        yaml_content = {
            'path': str(dataset_path),
            'train': 'train/images',
            'val': 'val/images',
            'names': {i: name for i, name in enumerate(self.classes)}
        }

        import yaml
        with open(dataset_path / 'dataset.yaml', 'w') as f:
            yaml.dump(yaml_content, f, sort_keys=False)
