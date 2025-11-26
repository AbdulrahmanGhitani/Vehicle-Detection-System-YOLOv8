# Vehicle Detection Tool

An desktop application for vehicle detection using YOLOv8, built with PySide6. This tool helps users understand object detection by providing an interactive interface for dataset preparation, augmentation, model training, and inference.

## Features

- Dataset preparation and format conversion (XML to YOLO)
- Image augmentation with real-time preview
- Model training with progress visualization
- Real-time inference on images
- Dark/Light mode support
- Statistics dashboard
- Export capabilities for results and statistics

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/vehicle-detection-tool.git
cd vehicle-detection-tool
```

Create and activate a virtual environment (recommended):

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python gui_main.py
```

Using the application:

- Select your dataset directory containing images and XML annotations
- Process the dataset to convert annotations to YOLO format
- Use the augmentation tab to enhance your dataset
- Train the model using the training tab
- Perform inference on new images using the inference tab

## Building Executable

Install PyInstaller:

```bash
pip install pyinstaller
```

Create the executable:

```bash
# Windows
pyinstaller --name VehicleDetector --windowed --onefile ^
  --add-data "vehicle_detection;vehicle_detection" ^
  --icon=path_to_icon.ico ^
  gui_main.py

# macOS/Linux
pyinstaller --name VehicleDetector --windowed --onefile \
  --add-data "vehicle_detection:vehicle_detection" \
  --icon=path_to_icon.ico \
  gui_main.py
```

The executable will be created in the `dist` directory.

## Troubleshooting

1. **CUDA/GPU Issues**
   - Ensure you have compatible NVIDIA drivers installed
   - Check CUDA version compatibility with PyTorch
   - If GPU issues persist, the app will automatically fall back to CPU

2. **Memory Usage**
   - Large datasets may require significant RAM
   - Reduce batch size if you encounter memory errors
   - Consider using dataset sampling for initial testing

3. **Common Errors**
   - "No module named 'vehicle_detection'": Ensure you're running from the correct directory
   - "CUDA out of memory": Reduce batch size or image size
   - "Error loading model": Check model path and permissions

## Directory Structure

```plaintext
vehicle_detection_tool/
├── gui_main.py              # Main application file
├── requirements.txt         # Dependencies
├── README.md               # Documentation
└── vehicle_detection/      # Core modules
    ├── __init__.py
    ├── data_processor.py   # Data preparation
    ├── augmentation.py     # Image augmentation
    ├── detector.py         # YOLOv8 interface
    ├── visualization.py    # Plot utilities
    ├── statistics.py       # Statistics dashboard
    └── styles.py          # UI themes
```

## Distribution Notes

### Windows Executable

The PyInstaller command creates a single `VehicleDetector.exe` in the `dist` folder. Users need:

- Windows 10 or later
- No Python installation required
- Minimum 8GB RAM recommended
- NVIDIA GPU optional but recommended

### macOS App

For macOS distribution:

- Use `--target-architecture universal2` for M1/Intel compatibility
- Code sign the app for Gatekeeper compatibility
- Consider using `create-dmg` for proper packaging

### Known Issues

1. First-time model download may be slow - the app will download YOLOv8 weights
2. Antivirus might flag the executable - consider code signing
3. Linux systems might need additional system libraries - document dependencies

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
