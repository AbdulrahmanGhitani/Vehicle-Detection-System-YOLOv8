"""
Style sheets for the Vehicle Detection GUI
"""

LIGHT_STYLE = """
QMainWindow, QWidget {
    background-color: #f0f0f0;
    color: #2c3e50;
}

QGroupBox {
    border: 1px solid #bdc3c7;
    border-radius: 5px;
    margin-top: 1em;
    padding-top: 0.5em;
}

QGroupBox::title {
    color: #2980b9;
}

QPushButton {
    background-color: #3498db;
    color: white;
    border: none;
    padding: 5px 15px;
    border-radius: 3px;
}

QPushButton:hover {
    background-color: #2980b9;
}

QLabel {
    color: #2c3e50;
}

QProgressBar {
    border: 1px solid #bdc3c7;
    border-radius: 3px;
    text-align: center;
}

QProgressBar::chunk {
    background-color: #3498db;
}
"""

DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #2c3e50;
    color: #ecf0f1;
}

QGroupBox {
    border: 1px solid #34495e;
    border-radius: 5px;
    margin-top: 1em;
    padding-top: 0.5em;
}

QGroupBox::title {
    color: #3498db;
}

QPushButton {
    background-color: #3498db;
    color: white;
    border: none;
    padding: 5px 15px;
    border-radius: 3px;
}

QPushButton:hover {
    background-color: #2980b9;
}

QLabel {
    color: #ecf0f1;
}

QProgressBar {
    border: 1px solid #34495e;
    border-radius: 3px;
    text-align: center;
}

QProgressBar::chunk {
    background-color: #3498db;
}

QTextEdit {
    background-color: #34495e;
    color: #ecf0f1;
    border: 1px solid #445566;
}

QSpinBox, QDoubleSpinBox {
    background-color: #34495e;
    color: #ecf0f1;
    border: 1px solid #445566;
}
"""
