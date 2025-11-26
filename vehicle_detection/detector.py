"""
Vehicle detection model training and inference using YOLOv8.
"""

import pathlib
from typing import Dict, List

import torch
from ultralytics import YOLO


class VehicleDetector:
    """Handles YOLOv8 model training and inference for vehicle detection."""

    def __init__(self, model_path: str = None):
        """Initialize the vehicle detector.

        Args:
            model_path: Path to a pre-trained model, or None to use YOLOv8n
        """
        self.model = YOLO(model_path if model_path else 'yolov8n.pt')
        self.class_names = None

    def train(self,
              data_yaml: str,
              epochs: int = 50,
              batch_size: int = 16,
              image_size: int = 640,
              device: str = None) -> None:
        """Train the YOLOv8 model.

        Args:
            data_yaml: Path to dataset YAML file
            epochs: Number of training epochs
            batch_size: Training batch size
            image_size: Input image size
            device: Device to train on ('cpu' or 'cuda')
        """
        # Load class names from YAML
        import yaml
        with open(data_yaml, 'r') as f:
            data_config = yaml.safe_load(f)
            self.class_names = data_config.get('names', {})

        # Train the model
        self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=image_size,
            device=device,
            save=True,
            plots=True
        )

    def evaluate(self, data_yaml: str) -> Dict:
        """Evaluate the model on validation data.

        Args:
            data_yaml: Path to dataset YAML file

        Returns:
            Dictionary of evaluation metrics
        """
        results = self.model.val(data=data_yaml)
        return results

    def predict(self,
                image_path: str,
                conf_threshold: float = 0.25,
                save_results: bool = True) -> List[Dict]:
        """Run inference on an image.

        Args:
            image_path: Path to input image
            conf_threshold: Confidence threshold for detections
            save_results: Whether to save detection results

        Returns:
            List of detection results
        """
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            save=save_results
        )
        return results

    def export_model(self, format: str = 'onnx') -> None:
        """Export the trained model to different formats.

        Args:
            format: Export format ('onnx', 'torchscript', etc.)
        """
        self.model.export(format=format)
