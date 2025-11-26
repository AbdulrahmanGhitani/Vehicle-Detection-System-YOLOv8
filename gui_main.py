"""
Vehicle Detection GUI Application using PySide6
"""

import sys
import pathlib
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSpinBox, QDoubleSpinBox,
    QTabWidget, QTextEdit, QProgressBar, QGroupBox, QToolBar,
    QMenu, QMenuBar
)
from PySide6.QtCore import Qt, Slot
import pandas as pd
import json
from datetime import datetime

from vehicle_detection.data_processor import DataProcessor
from vehicle_detection.augmentation import AugmentationPipeline
from vehicle_detection.detector import VehicleDetector
from vehicle_detection.visualization import (
    EnhancedPlotWidget, MetricsPlotWidget, DetectionPreviewWidget
)
from vehicle_detection.statistics import StatisticsDashboard
from vehicle_detection.styles import LIGHT_STYLE, DARK_STYLE


class PlotWidget(QWidget):
    """Widget for displaying matplotlib plots"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvas(self.figure)
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)

    def clear(self):
        self.ax.clear()
        self.canvas.draw()

    def show_image(self, image):
        self.ax.clear()
        self.ax.imshow(image)
        self.ax.axis('off')
        self.canvas.draw()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Detection Tool")
        self.setMinimumSize(1024, 768)

        # Initialize components
        self.data_processor = None
        self.augmentation = None
        self.detector = None
        self.dark_mode = False

        # Create menu bar
        self.create_menu_bar()

        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # Add statistics dashboard
        self.stats_dashboard = StatisticsDashboard()
        layout.addWidget(self.stats_dashboard)

        # Create tab widget
        tabs = QTabWidget()
        layout.addWidget(tabs)

        # Apply initial style
        self.apply_style()        # Add tabs
        tabs.addTab(self.create_data_tab(), "Data Preparation")
        tabs.addTab(self.create_augmentation_tab(), "Augmentation")
        tabs.addTab(self.create_training_tab(), "Training")
        tabs.addTab(self.create_inference_tab(), "Inference")

        # Add status bar for messages
        self.statusBar().showMessage("Ready")

    def create_data_tab(self):
        """Create the data preparation tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Input directory selection
        input_group = QGroupBox("Input Directory")
        input_layout = QHBoxLayout(input_group)
        self.input_path_label = QLabel("No directory selected")
        input_layout.addWidget(self.input_path_label)
        select_btn = QPushButton("Select Directory")
        select_btn.clicked.connect(self.select_input_directory)
        input_layout.addWidget(select_btn)
        layout.addWidget(input_group)

        # Dataset split settings
        split_group = QGroupBox("Dataset Split")
        split_layout = QHBoxLayout(split_group)
        split_layout.addWidget(QLabel("Train Split Ratio:"))
        self.split_ratio = QDoubleSpinBox()
        self.split_ratio.setRange(0.1, 0.9)
        self.split_ratio.setValue(0.8)
        self.split_ratio.setSingleStep(0.1)
        split_layout.addWidget(self.split_ratio)
        layout.addWidget(split_group)

        # Process button
        process_btn = QPushButton("Process Dataset")
        process_btn.clicked.connect(self.process_dataset)
        layout.addWidget(process_btn)

        # Output area
        self.data_output = QTextEdit()
        self.data_output.setReadOnly(True)
        layout.addWidget(self.data_output)

        return widget

    def create_augmentation_tab(self):
        """Create the augmentation tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Augmentation settings
        settings_group = QGroupBox("Augmentation Settings")
        settings_layout = QVBoxLayout(settings_group)

        # Add augmentation parameters
        params_layout = QHBoxLayout()

        # Flip probability
        params_layout.addWidget(QLabel("Flip Probability:"))
        self.flip_prob = QDoubleSpinBox()
        self.flip_prob.setRange(0, 1)
        self.flip_prob.setValue(0.5)
        self.flip_prob.setSingleStep(0.1)
        params_layout.addWidget(self.flip_prob)

        # Rotation degrees
        params_layout.addWidget(QLabel("Rotation Degrees:"))
        self.rotation = QSpinBox()
        self.rotation.setRange(0, 180)
        self.rotation.setValue(15)
        params_layout.addWidget(self.rotation)

        settings_layout.addLayout(params_layout)
        layout.addWidget(settings_group)

        # Preview area
        preview_group = QGroupBox("Preview")
        preview_layout = QHBoxLayout(preview_group)
        self.original_plot = PlotWidget()
        self.augmented_plot = PlotWidget()
        preview_layout.addWidget(self.original_plot)
        preview_layout.addWidget(self.augmented_plot)
        layout.addWidget(preview_group)

        # Augment button
        augment_btn = QPushButton("Augment Dataset")
        augment_btn.clicked.connect(self.augment_dataset)
        layout.addWidget(augment_btn)

        return widget

    def create_training_tab(self):
        """Create the training tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Training settings
        settings_group = QGroupBox("Training Settings")
        settings_layout = QVBoxLayout(settings_group)

        # Add training parameters
        params_layout = QHBoxLayout()

        # Epochs
        params_layout.addWidget(QLabel("Epochs:"))
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setValue(50)
        params_layout.addWidget(self.epochs)

        # Batch size
        params_layout.addWidget(QLabel("Batch Size:"))
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 64)
        self.batch_size.setValue(16)
        params_layout.addWidget(self.batch_size)

        settings_layout.addLayout(params_layout)
        layout.addWidget(settings_group)

        # Training progress
        self.training_progress = QProgressBar()
        layout.addWidget(self.training_progress)

        # Training plot
        self.training_plot = PlotWidget()
        layout.addWidget(self.training_plot)

        # Train button
        train_btn = QPushButton("Train Model")
        train_btn.clicked.connect(self.train_model)
        layout.addWidget(train_btn)

        return widget

    def create_inference_tab(self):
        """Create the inference tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Model selection
        model_group = QGroupBox("Model Selection")
        model_layout = QHBoxLayout(model_group)
        self.model_path_label = QLabel("No model selected")
        model_layout.addWidget(self.model_path_label)
        select_model_btn = QPushButton("Select Model")
        select_model_btn.clicked.connect(self.select_model)
        model_layout.addWidget(select_model_btn)
        layout.addWidget(model_group)

        # Inference settings
        settings_group = QGroupBox("Inference Settings")
        settings_layout = QHBoxLayout(settings_group)
        settings_layout.addWidget(QLabel("Confidence Threshold:"))
        self.conf_threshold = QDoubleSpinBox()
        self.conf_threshold.setRange(0, 1)
        self.conf_threshold.setValue(0.25)
        self.conf_threshold.setSingleStep(0.05)
        settings_layout.addWidget(self.conf_threshold)
        layout.addWidget(settings_group)

        # Result display
        self.inference_plot = PlotWidget()
        layout.addWidget(self.inference_plot)

        # Inference button
        infer_btn = QPushButton("Run Inference")
        infer_btn.clicked.connect(self.run_inference)
        layout.addWidget(infer_btn)

        return widget

    @Slot()
    def select_input_directory(self):
        """Select input directory for dataset"""
        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Input Directory")
        if dir_path:
            self.input_path_label.setText(dir_path)

    @Slot()
    def process_dataset(self):
        """Process the dataset"""
        if not self.input_path_label.text() or self.input_path_label.text() == "No directory selected":
            self.statusBar().showMessage("Please select an input directory")
            return

        try:
            self.data_processor = DataProcessor(
                pathlib.Path(self.input_path_label.text()))
            dataset_path = self.data_processor.setup_yolo_dataset(
                split_ratio=self.split_ratio.value())
            self.data_output.append(
                f"Dataset processed successfully\nOutput path: {dataset_path}")
            self.statusBar().showMessage("Dataset processing complete")
        except Exception as e:
            self.data_output.append(f"Error processing dataset: {str(e)}")
            self.statusBar().showMessage("Error processing dataset")

    @Slot()
    def augment_dataset(self):
        """Augment the dataset"""
        if not self.data_processor:
            self.statusBar().showMessage("Please process the dataset first")
            return

        try:
            self.augmentation = AugmentationPipeline(config={
                'flip_prob': self.flip_prob.value(),
                'rotate_degrees': self.rotation.value(),
                'brightness': 0.2,
                'contrast': 0.2
            })

            dataset_path = pathlib.Path(
                self.input_path_label.text()) / "dataset"
            self.augmentation.augment_dataset(
                dataset_path, augmentation_factor=2)
            self.statusBar().showMessage("Dataset augmentation complete")
        except Exception as e:
            self.statusBar().showMessage(f"Error augmenting dataset: {str(e)}")

    @Slot()
    def train_model(self):
        """Train the model"""
        if not self.data_processor:
            self.statusBar().showMessage("Please process the dataset first")
            return

        try:
            self.detector = VehicleDetector()
            dataset_path = pathlib.Path(
                self.input_path_label.text()) / "dataset"

            self.detector.train(
                data_yaml=str(dataset_path / 'dataset.yaml'),
                epochs=self.epochs.value(),
                batch_size=self.batch_size.value(),
                image_size=640
            )

            self.statusBar().showMessage("Model training complete")
        except Exception as e:
            self.statusBar().showMessage(f"Error training model: {str(e)}")

    @Slot()
    def select_model(self):
        """Select a trained model file"""
        model_path, _ = QFileDialog.getOpenFileName(
            self, "Select Model", "", "Model Files (*.pt);;All Files (*)"
        )
        if model_path:
            self.model_path_label.setText(model_path)

    @Slot()
    def run_inference(self):
        """Run inference on an image"""
        if not self.model_path_label.text() or self.model_path_label.text() == "No model selected":
            self.statusBar().showMessage("Please select a model")
            return

        image_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.jpg *.png);;All Files (*)"
        )
        if not image_path:
            return

        try:
            detector = VehicleDetector(self.model_path_label.text())
            results = detector.predict(
                image_path,
                conf_threshold=self.conf_threshold.value()
            )

            # Display results
            self.inference_plot.show_image(results[0].plot())
            self.statusBar().showMessage("Inference complete")
        except Exception as e:
            self.statusBar().showMessage(f"Error running inference: {str(e)}")

    def create_menu_bar(self):
        """Create the application menu bar"""
        menubar = self.menuBar()

        # View menu
        view_menu = menubar.addMenu("View")

        # Dark mode toggle
        toggle_theme = view_menu.addAction("Toggle Dark Mode")
        toggle_theme.triggered.connect(self.toggle_dark_mode)

        # Export menu
        export_menu = menubar.addMenu("Export")

        # Export results
        export_results = export_menu.addAction("Export Results")
        export_results.triggered.connect(self.export_results)

        # Export statistics
        export_stats = export_menu.addAction("Export Statistics")
        export_stats.triggered.connect(self.export_statistics)

    def apply_style(self):
        """Apply the current style theme"""
        self.setStyleSheet(DARK_STYLE if self.dark_mode else LIGHT_STYLE)

    @Slot()
    def toggle_dark_mode(self):
        """Toggle between dark and light mode"""
        self.dark_mode = not self.dark_mode
        self.apply_style()

    @Slot()
    def export_results(self):
        """Export current results to JSON"""
        if not hasattr(self, 'current_results'):
            self.statusBar().showMessage("No results to export")
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export Results",
            f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "JSON Files (*.json)"
        )

        if filename:
            try:
                # Convert results to serializable format
                results_dict = {
                    'timestamp': datetime.now().isoformat(),
                    'detections': [
                        {
                            'class': int(box.cls),
                            'confidence': float(box.conf),
                            'bbox': box.xywh.tolist()[0]
                        }
                        for box in self.current_results[0].boxes
                    ]
                }

                with open(filename, 'w') as f:
                    json.dump(results_dict, f, indent=2)

                self.statusBar().showMessage(f"Results exported to {filename}")
            except Exception as e:
                self.statusBar().showMessage(
                    f"Error exporting results: {str(e)}")

    @Slot()
    def export_statistics(self):
        """Export current statistics to JSON"""
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export Statistics",
            f"stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "JSON Files (*.json)"
        )

        if filename:
            try:
                stats_dict = {
                    'timestamp': datetime.now().isoformat(),
                    'dataset_stats': self.current_stats,
                    'training_metrics': self.current_metrics if hasattr(self, 'current_metrics') else {}
                }

                with open(filename, 'w') as f:
                    json.dump(stats_dict, f, indent=2)

                self.statusBar().showMessage(
                    f"Statistics exported to {filename}")
            except Exception as e:
                self.statusBar().showMessage(
                    f"Error exporting statistics: {str(e)}")

    def update_statistics(self):
        """Update the statistics dashboard"""
        if not self.data_processor:
            return

        try:
            dataset_path = pathlib.Path(
                self.input_path_label.text()) / "dataset"
            total_images = len(list(dataset_path.glob('train/images/*.jpg')))
            total_objects = 0
            objects_per_image = []

            # Count objects
            for label_file in dataset_path.glob('train/labels/*.txt'):
                with open(label_file) as f:
                    objects = len(f.readlines())
                    total_objects += objects
                    objects_per_image.append(objects)

            # Calculate statistics
            self.current_stats = {
                'total_images': total_images,
                'total_objects': total_objects,
                'classes_count': len(self.data_processor.classes),
                'avg_objects': total_objects / total_images if total_images > 0 else 0
            }

            # Update dashboard
            self.stats_dashboard.update_stats(self.current_stats)
        except Exception as e:
            self.statusBar().showMessage(
                f"Error updating statistics: {str(e)}")

    def main():
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        sys.exit(app.exec())
