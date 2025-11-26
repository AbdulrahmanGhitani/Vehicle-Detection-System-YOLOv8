"""
Custom visualization widgets for the Vehicle Detection GUI
"""

import numpy as np
import pandas as pd
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QComboBox, QPushButton, QGroupBox
)
from PySide6.QtCore import Qt, Slot
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar
)


class EnhancedPlotWidget(QWidget):
    """Enhanced widget for displaying matplotlib plots with toolbar and controls"""

    def __init__(self, parent=None, title="Plot"):
        super().__init__(parent)
        self.setMinimumSize(400, 300)

        # Create main layout
        layout = QVBoxLayout(self)

        # Add title
        title_label = QLabel(title)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        # Create matplotlib figure
        self.figure, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvas(self.figure)

        # Add toolbar
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        # Add controls if needed
        self.controls = QWidget()
        controls_layout = QHBoxLayout(self.controls)

        # Add plot type selector
        self.plot_type = QComboBox()
        self.plot_type.addItems(["Line", "Scatter", "Bar", "Image"])
        controls_layout.addWidget(QLabel("Plot Type:"))
        controls_layout.addWidget(self.plot_type)

        # Add export button
        export_btn = QPushButton("Export")
        export_btn.clicked.connect(self.export_plot)
        controls_layout.addWidget(export_btn)

        layout.addWidget(self.controls)

    def clear(self):
        """Clear the current plot"""
        self.ax.clear()
        self.canvas.draw()

    def show_image(self, image):
        """Display an image"""
        self.clear()
        self.ax.imshow(image)
        self.ax.axis('off')
        self.canvas.draw()

    def plot_data(self, data, kind='line', **kwargs):
        """Plot data with specified type

        Args:
            data: Data to plot (numpy array, pandas DataFrame, etc.)
            kind: Type of plot ('line', 'scatter', 'bar', 'image')
            **kwargs: Additional plotting arguments
        """
        self.clear()

        if kind == 'line':
            if isinstance(data, pd.DataFrame):
                for column in data.columns:
                    self.ax.plot(
                        data.index, data[column], label=column, **kwargs)
                self.ax.legend()
            else:
                self.ax.plot(data, **kwargs)

        elif kind == 'scatter':
            if 'x' in kwargs and 'y' in kwargs:
                self.ax.scatter(kwargs['x'], kwargs['y'], **kwargs)
            else:
                self.ax.scatter(range(len(data)), data, **kwargs)

        elif kind == 'bar':
            if isinstance(data, pd.DataFrame):
                data.plot(kind='bar', ax=self.ax, **kwargs)
            else:
                self.ax.bar(range(len(data)), data, **kwargs)

        elif kind == 'image':
            self.ax.imshow(data, **kwargs)
            self.ax.axis('off')

        self.canvas.draw()

    @Slot()
    def export_plot(self):
        """Export the current plot"""
        from PySide6.QtWidgets import QFileDialog

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export Plot",
            "",
            "PNG Files (*.png);;PDF Files (*.pdf);;All Files (*)"
        )

        if filename:
            self.figure.savefig(filename, bbox_inches='tight', dpi=300)


class MetricsPlotWidget(EnhancedPlotWidget):
    """Specialized widget for displaying training metrics"""

    def __init__(self, parent=None):
        super().__init__(parent, title="Training Metrics")

        # Add metric selector
        self.metric_selector = QComboBox()
        self.metric_selector.addItems([
            "Loss", "mAP", "Precision", "Recall"
        ])
        self.metric_selector.currentTextChanged.connect(
            self.update_metric_view)

        # Add to controls layout
        self.controls.layout().addWidget(QLabel("Metric:"))
        self.controls.layout().addWidget(self.metric_selector)

    def update_metrics(self, metrics_df):
        """Update the plot with new training metrics

        Args:
            metrics_df: pandas DataFrame containing training metrics
        """
        self.metrics_data = metrics_df
        self.update_metric_view()

    def update_metric_view(self):
        """Update the plot based on selected metric"""
        if not hasattr(self, 'metrics_data'):
            return

        metric = self.metric_selector.currentText().lower()
        if metric == 'loss':
            columns = [
                col for col in self.metrics_data.columns if 'loss' in col]
        elif metric == 'map':
            columns = [col for col in self.metrics_data.columns if 'map' in col]
        else:
            columns = [
                col for col in self.metrics_data.columns if metric in col]

        if columns:
            self.plot_data(
                self.metrics_data[columns],
                kind='line',
                marker='o'
            )
            self.ax.set_xlabel('Epoch')
            self.ax.set_ylabel(metric.capitalize())
            self.ax.grid(True)


class DetectionPreviewWidget(EnhancedPlotWidget):
    """Specialized widget for displaying detection results"""

    def __init__(self, parent=None):
        super().__init__(parent, title="Detection Preview")

        # Add confidence threshold slider
        from PySide6.QtWidgets import QSlider
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(0, 100)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self.update_preview)

        # Add to controls layout
        self.controls.layout().addWidget(QLabel("Confidence:"))
        self.controls.layout().addWidget(self.conf_slider)

    def show_detections(self, results, classes=None):
        """Display detection results

        Args:
            results: YOLO detection results
            classes: List of class names
        """
        self.results = results
        self.classes = classes
        self.update_preview()

    def update_preview(self):
        """Update the preview based on confidence threshold"""
        if not hasattr(self, 'results'):
            return

        conf_thresh = self.conf_slider.value() / 100
        # Filter detections based on confidence
        # This is placeholder - actual implementation depends on your YOLO results format
        filtered_results = self.results  # Add filtering logic here
        self.show_image(filtered_results[0].plot())
