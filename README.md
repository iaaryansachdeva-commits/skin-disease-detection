
#  Skin Disease Detection Using CNN

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Domain-Healthcare%20AI-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Research%20Project-success?style=for-the-badge" />
</p>

<p align="center">
  A deep learning-based skin lesion classification system that leverages
  Convolutional Neural Networks (CNNs) to classify dermatoscopic images
  into seven different skin lesion categories.
</p>

---

##  Overview

Skin conditions can vary significantly in appearance, making visual identification challenging. Early recognition and classification of suspicious skin lesions can support timely medical assessment and improve awareness of potential skin abnormalities.

This project explores the application of **Convolutional Neural Networks (CNNs)** in automated skin lesion classification.

Using the HAM10000 (Human Against Machine with 10,000 training images) dataset, the model learns visual patterns from dermatoscopic images and predicts one of seven skin lesion categories.

The implementation covers the complete deep learning workflow, including dataset preparation, exploratory data analysis, preprocessing, class balancing, CNN architecture development, model training, and performance evaluation.

##  Problem Statement

Skin lesion classification is a challenging computer vision problem due to:

- Visual similarities between different skin lesion categories.
- Significant variations in lesion shape, colour, texture, and structure.
- Imbalanced datasets, where certain lesion categories contain considerably more samples than others.
- The complexity of extracting meaningful visual features from medical images.

Traditional image classification approaches often struggle to capture these complex visual patterns.

**Objective:** Develop a CNN-based image classification model capable of learning spatial and visual features from skin lesion images and categorizing them into seven predefined classes.

##  Proposed Solution

The project implements a custom Convolutional Neural Network using TensorFlow and Keras.

The workflow consists of:

1. Loading the HAM10000 dataset.
2. Exploring the distribution of skin lesion categories.
3. Splitting the dataset into training and testing subsets.
4. Applying Random Over-Sampling to address class imbalance in the training data.
5. Reshaping RGB image data into CNN-compatible tensors.
6. Building a multi-layer CNN architecture to extract hierarchical image features.
7. Training the model using the Adam optimizer.
8. Evaluating predictions using accuracy, loss, and confusion matrices.
9. Supporting predictions on uploaded skin lesion images.

The model uses a Softmax output layer to generate probability scores across seven lesion categories.

##  Dataset

### HAM10000 — Human Against Machine with 10,000 Training Images

The project uses the publicly available **HAM10000 dataset**, a collection of dermatoscopic images representing different pigmented skin lesions.

**Dataset source:**

[HAM10000 – Skin Cancer MNIST Dataset on Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

The implementation uses the preprocessed RGB CSV file:

`hmnist_28_28_RGB.csv`

Each image is represented as a flattened RGB pixel array and reshaped into a 28 × 28 × 3 image tensor before being passed to the CNN.

### Dataset Classes

The model predicts the following seven categories:

| Label | Class | Description |
|---|---|---|
| 0 | AKIEC | Actinic keratoses and intraepithelial carcinoma |
| 1 | BCC | Basal cell carcinoma |
| 2 | BKL | Benign keratosis-like lesions |
| 3 | DF | Dermatofibroma |
| 4 | NV | Melanocytic nevi |
| 5 | VASC | Pyogenic granulomas and hemorrhage |
| 6 | MEL | Melanoma |

### Dataset Distribution

| Parameter | Value |
|---|---|
| Dataset | HAM10000 |
| Total images | 10,015 |
| Image dimensions | 28 × 28 |
| Image channels | 3 (RGB) |
| Number of classes | 7 |
| Training split | 80% |
| Testing split | 20% |
| Training samples | 8,012 |
| Testing samples | 2,003 |

##  Model Architecture

A custom Sequential CNN architecture is implemented using TensorFlow/Keras.

The architecture combines convolutional feature extraction, spatial downsampling, regularization, and fully connected classification layers.

### Architecture Components

| Component | Configuration | Purpose |
|---|---|---|
| Conv2D | 16 filters, 3×3 | Initial feature extraction |
| MaxPooling2D | 2×2 | Spatial downsampling |
| BatchNormalization | — | Stabilizes training |
| Conv2D | 32 filters, 3×3 | Feature extraction |
| Conv2D | 64 filters, 3×3 | Deeper feature extraction |
| MaxPooling2D | 2×2 | Spatial downsampling |
| BatchNormalization | — | Training stabilization |
| Conv2D | 128 filters, 3×3 | High-level feature extraction |
| Conv2D | 256 filters, 3×3 | Advanced feature extraction |
| Flatten | — | Converts feature maps into vectors |
| Dropout | 0.2 | Reduces overfitting |
| Dense | 256 neurons | Classification feature learning |
| Dense | 128 neurons | Feature refinement |
| Dense | 64 neurons | Feature refinement |
| Dense | 32 neurons | Final feature representation |
| Dense | 7 neurons, Softmax | Seven-class classification |

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Evaluation metric | Accuracy |
| Total epochs | 50 |
| Batch size | 128 |
| Validation split | 20% of training data |
| Checkpoint | best_model.h5 |

##  Project Workflow

The complete pipeline follows these stages:

1. **Data Acquisition:** Retrieve the HAM10000 dataset from Kaggle.
2. **Data Exploration:** Examine dataset structure and class distribution.
3. **Data Splitting:** Divide the dataset into training and testing sets.
4. **Class Balancing:** Apply RandomOverSampler to the training data.
5. **Image Preparation:** Reshape flattened pixel arrays into RGB image tensors.
6. **CNN Development:** Construct the multi-layer convolutional architecture.
7. **Model Training:** Train the network using Adam optimization.
8. **Model Checkpointing:** Save the best-performing model weights.
9. **Performance Evaluation:** Examine training curves and confusion matrices.
10. **Prediction:** Classify uploaded skin lesion images into the seven categories.

##  Model Evaluation

The project includes multiple evaluation techniques to examine model behaviour.

### 1. Training and Validation Accuracy

Tracks the accuracy of the model across training epochs and compares training performance with validation performance.

### 2. Training and Validation Loss

Visualizes the loss curves to understand model convergence and identify potential overfitting.

### 3. Confusion Matrix

Evaluates classification behaviour by comparing actual and predicted lesion categories.

### 4. Normalized Confusion Matrix

Displays the proportion of predictions across classes, making it easier to examine class-wise classification patterns.

The evaluation pipeline uses:

- `model.evaluate()` for test loss and accuracy.
- `confusion_matrix()` from Scikit-learn.
- Matplotlib and Seaborn for visualization.

## 🛠️ Tech Stack & Skills

### Programming Language
- Python

### Deep Learning & Machine Learning
- Convolutional Neural Networks (CNN)
- TensorFlow
- Keras
- Deep Learning
- Multi-class Image Classification
- Adam Optimization
- Model Checkpointing
- Random Over-Sampling

### Data Processing & Analysis
- NumPy
- Pandas
- Scikit-learn
- Imbalanced-learn
- Data Preprocessing
- Exploratory Data Analysis (EDA)
- Class Distribution Analysis

### Data Visualization
- Matplotlib
- Seaborn
- Accuracy and Loss Curves
- Confusion Matrix Visualization

### Image Processing
- Pillow (PIL)
- RGB Image Processing
- Image Resizing
- Image Reshaping
- Pixel Array Manipulation

### Development Environment
- Jupyter Notebook
- Google Colab
- Kaggle Datasets
- Python-based ML Workflow

##  Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/skin-disease-detection.git

cd skin-disease-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn tensorflow scikit-learn imbalanced-learn pillow kagglehub
```

### 4. Download the Dataset

Download the dataset from:

https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

Ensure that `hmnist_28_28_RGB.csv` is accessible to the notebook.

### 5. Run the Notebook

Open the notebook:

```bash
jupyter notebook
```

Execute `SKINDETECTION CNN.ipynb` sequentially to reproduce the preprocessing, training, evaluation, and prediction workflow.

**Note:** The notebook contains Google Colab-specific upload functionality. When running locally, replace that upload mechanism with a local file path.

##  Repository Structure

```text
skin-disease-detection/
│
├── SKINDETECTION CNN.ipynb
├── README.md
│
└── .gitignore         
```

The trained model checkpoint is generated during training and is not necessarily included in the repository.

##  Future Improvements

Potential directions for extending the project:

- Experiment with transfer learning architectures such as EfficientNet, ResNet, and MobileNet.
- Introduce image augmentation to improve generalization.
- Apply normalization and more robust preprocessing techniques.
- Use stratified splitting and independent validation data.
- Explore precision, recall, F1-score, and per-class performance.
- Add Grad-CAM visualizations to improve model interpretability.
- Develop a web-based interface for image submission and prediction.
- Evaluate performance on external datasets to assess generalization.

##  Limitations & Medical Disclaimer

This project is an educational and experimental deep learning implementation.

- It is not a clinically validated diagnostic system.
- Model predictions should not be interpreted as medical diagnoses.
- Performance may vary across image quality, skin types, acquisition devices, and lesion categories.
- Class balancing does not automatically eliminate dataset bias.
- Medical evaluation and diagnosis must be performed by qualified healthcare professionals.

**This model is intended for research and learning purposes only, not for clinical decision-making or self-diagnosis.**

##  References & Resources

- [HAM10000 Dataset – Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Imbalanced-learn Documentation](https://imbalanced-learn.org/stable/)
- [Pillow Documentation](https://pillow.readthedocs.io/)

---

<p align="center">
  <b>Built with Python, Deep Learning & Computer Vision.</b>
  <br/>
  Exploring the intersection of AI and healthcare.
</p>
