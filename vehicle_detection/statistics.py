"""
Statistics dashboard widget for the Vehicle Detection GUI
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QGridLayout, QFrame
)
from PySide6.QtCore import Qt


class StatCard(QFrame):
    """A card-style widget for displaying a statistic"""

    def __init__(self, title, value="", parent=None):
        super().__init__(parent)
        self.setFrameStyle(QFrame.Panel | QFrame.Raised)
        self.setLineWidth(1)

        layout = QVBoxLayout(self)

        # Title
        title_label = QLabel(title)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-weight: bold; color: #3498db;")
        layout.addWidget(title_label)

        # Value
        self.value_label = QLabel(str(value))
        self.value_label.setAlignment(Qt.AlignCenter)
        self.value_label.setStyleSheet("font-size: 16px;")
        layout.addWidget(self.value_label)

    def update_value(self, value):
        """Update the displayed value"""
        self.value_label.setText(str(value))


class StatisticsDashboard(QWidget):
    """Dashboard widget displaying project statistics"""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # Title
        title = QLabel("Project Statistics")
        title.setStyleSheet("font-size: 14px; font-weight: bold;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Cards grid
        grid = QGridLayout()

        # Create stat cards
        self.total_images = StatCard("Total Images", "0")
        self.total_objects = StatCard("Total Objects", "0")
        self.classes_count = StatCard("Unique Classes", "0")
        self.avg_objects = StatCard("Avg Objects/Image", "0.0")

        # Add cards to grid
        grid.addWidget(self.total_images, 0, 0)
        grid.addWidget(self.total_objects, 0, 1)
        grid.addWidget(self.classes_count, 1, 0)
        grid.addWidget(self.avg_objects, 1, 1)

        layout.addLayout(grid)

    def update_stats(self, stats_dict):
        """Update all statistics

        Args:
            stats_dict: Dictionary containing statistics to display
        """
        if 'total_images' in stats_dict:
            self.total_images.update_value(stats_dict['total_images'])
        if 'total_objects' in stats_dict:
            self.total_objects.update_value(stats_dict['total_objects'])
        if 'classes_count' in stats_dict:
            self.classes_count.update_value(stats_dict['classes_count'])
        if 'avg_objects' in stats_dict:
            self.avg_objects.update_value(f"{stats_dict['avg_objects']:.2f}")
