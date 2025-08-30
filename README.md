# Industrial Casting Defect Detection Project

## Overview
This project implements an automated defect detection system for industrial casting products using both traditional machine learning (HOG + SVM/Random Forest) and deep learning (CNN) approaches.

**Production line images → HOG/CNN → Defect detection**

## Features
- **HOG Feature Extraction**: Histogram of Oriented Gradients for feature extraction
- **Multiple ML Models**: Support Vector Machine (SVM) and Random Forest classifiers
- **Deep CNN Model**: Convolutional Neural Network with data augmentation
- **Comprehensive Evaluation**: Confusion matrices, classification reports, and visualizations
- **Real-time Prediction**: Single image defect prediction capability

## Dataset
- **Source**: Real-Life Industrial Dataset of Casting Product from Kaggle
- **Link**: https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product
- **Classes**: 
  - `def_front`: Defective castings
  - `ok_front`: Non-defective castings
- **Image Count**: ~7,000+ training images, ~700+ test images
- **Image Size**: 512x512 (resized to 128x128 for processing)

## Requirements

### System Requirements
- **Python**: 3.7 or higher
- **RAM**: Minimum 8GB (16GB recommended for CNN training)
- **Storage**: At least 5GB free space
- **GPU**: Optional but recommended for faster CNN training

### Python Packages
Install all required packages using:
```bash
pip install -r requirements.txt
```

#### Core Dependencies
- **Computer Vision**: `opencv-python`, `scikit-image`, `Pillow`
- **Machine Learning**: `scikit-learn`
- **Deep Learning**: `tensorflow`, `keras`
- **Data Processing**: `numpy`, `pandas`
- **Visualization**: `matplotlib`, `seaborn`

## Installation & Setup

### 1. Clone/Download Project
```bash
# If using git
git clone <repository-url>
cd casting-defect-detection

# Or download and extract the project folder
```

### 2. Install Dependencies
```bash
# Install all requirements
pip install -r requirements.txt

# Or install individually
pip install opencv-python scikit-image scikit-learn tensorflow matplotlib seaborn
```

### 3. Download Dataset
1. Download from Kaggle: [Casting Product Dataset](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
2. Extract to project directory
3. Organize as:
```
casting_data/
├── train/
│   ├── def_front/  (defective castings)
│   └── ok_front/   (non-defective castings)
└── test/
    ├── def_front/
    └── ok_front/
```

### 4. Update Data Path
In your notebook, update the data path:
```python
data_path = './casting_data/casting_data'  # Adjust this path
```

## Usage

### Quick Start
1. Open the Jupyter notebook: `casting_defect_detection.ipynb`
2. Run cells sequentially from top to bottom
3. The system will automatically:
   - Load/create dataset
   - Extract HOG features
   - Train ML models (SVM, Random Forest)
   - Train CNN model
   - Compare all models
   - Generate visualizations

### Expected Execution Time
- **HOG + ML Models**: 5-15 minutes
- **CNN Training**: 15-45 minutes (GPU) / 30-60 minutes (CPU)
- **Total**: 20-60 minutes depending on hardware

### Model Performance
- **HOG + SVM**: ~85-90% accuracy
- **HOG + Random Forest**: ~88-92% accuracy  
- **CNN**: ~92-96% accuracy

## Project Structure
```
casting_defect_detection/
├── main.py                          # Original Python script
├── casting_defect_detection.ipynb   # Jupyter notebook
├── requirements.txt                 # Python dependencies
├── README.md                       # This file
├── casting_data/                   # Dataset directory
│   ├── train/
│   │   ├── def_front/
│   │   └── ok_front/
│   └── test/
│       ├── def_front/
│       └── ok_front/
└── casting_512x512/                # Alternative dataset
    ├── def_front/
    └── ok_front/
```

## Key Functions

### Data Loading
- `load_dataset()`: Load real casting images
- `create_sample_data()`: Generate synthetic data for testing

### Feature Extraction
- `extract_hog_features()`: Extract HOG features from images
- `visualize_hog()`: Visualize HOG feature extraction

### Model Training
- `train_hog_models()`: Train SVM and Random Forest
- `train_cnn_model()`: Train CNN with data augmentation

### Evaluation

### Prediction
- `predict_single_image()`: Single image defect prediction

### Analysis & Interpretation
- `analyze_dataset_distribution(detector)`: Visualizes the dataset distribution (defective vs. non-defective) and prints summary statistics. Run this after initializing and loading data to understand your dataset balance.
- `feature_importance_analysis(detector)`: Plots the feature importances from the Random Forest model trained on HOG features and prints the top 10 most important features. Use this after training models to interpret which features are most influential for defect detection.

#### How to Use in Notebook
After running the main detection system, add and execute these cells:
```python
analyze_dataset_distribution(detector)
feature_importance_analysis(detector)
```
This will display the dataset analysis pie chart and the HOG feature importance plot, along with printed summaries in the notebook output.

## Troubleshooting

### Common Issues
1. **Memory Error**: Reduce batch size or image resolution
2. **CUDA Error**: Install CPU version of TensorFlow
3. **Import Error**: Check Python version and install missing packages
4. **Dataset Not Found**: Verify data path and folder structure

### Performance Tips
- Use GPU for CNN training if available
- Reduce image resolution for faster processing
- Use smaller dataset for initial testing
- Enable early stopping in CNN training

## Contributing
Feel free to contribute improvements:
- Bug fixes
- Performance optimizations
- Additional model architectures
- Better visualization tools

## License
This project is for educational and research purposes.

## Contact
For questions or issues, please refer to the project documentation or create an issue in the repository.

---

**Note**: This project demonstrates both traditional ML and deep learning approaches for industrial defect detection. The CNN model typically provides the best performance but requires more computational resources.

