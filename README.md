# Face Mask Detection with CNN

A Convolutional Neural Network (CNN) implementation for classifying whether individuals in images are wearing face masks or not, achieving **93.92% accuracy** after data augmentation optimization.

## 🎯 Project Overview

This project demonstrates the application of deep learning for COVID-19 safety compliance monitoring. The model can accurately distinguish between people wearing masks and those without masks, making it suitable for real-time monitoring systems in public spaces.

## 📊 Dataset

- **Total Images:** 7,553
- **Classes:** 2 (with_mask, without_mask)
- **Image Size:** 102 × 136 pixels
- **Split Ratio:**
  - Training: 80% (6,042 images)
  - Validation: 10% (755 images)
  - Testing: 10% (756 images)

## 🏗️ Model Architecture

The model uses a LeNet-inspired CNN architecture:

```
- Conv2D (6 filters, 5×5 kernel) + ReLU
- AveragePooling2D (2×2)
- Conv2D (16 filters, 5×5 kernel) + ReLU
- AveragePooling2D (2×2)
- Flatten
- Dense (120 units) + ReLU
- Dense (84 units) + ReLU
- Dense (2 units) + Softmax
```

**Total Parameters:** 1,322,766 (5.05 MB)

## 🚀 Performance Metrics

### Initial Model (Without Augmentation)
- **Test Accuracy:** 89.29%
- **Test Loss:** 0.3004
- Showed signs of overfitting after epoch 2-3

### Optimized Model (With Data Augmentation)
- **Test Accuracy:** 93.92%
- **Test Loss:** 0.2080
- Better generalization with stable validation performance

### Detailed Classification Report

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Without Mask | 0.9497 | 0.9356 | 0.9426 |
| With Mask | 0.9274 | 0.9432 | 0.9352 |
| **Overall Accuracy** | | | **93.92%** |

## 🔧 Technologies Used

- **Python 3.x**
- **TensorFlow/Keras** - Deep learning framework
- **NumPy** - Numerical computing
- **Matplotlib** - Visualization
- **Scikit-learn** - Evaluation metrics
- **Google Colab** - Development environment

## 📈 Key Improvements

### Data Augmentation Techniques Applied:
- Rotation: ±15 degrees
- Width/Height Shift: 10%
- Shear Transformation: 10%
- Zoom: 10%
- Horizontal Flip
- Fill Mode: Nearest

### Results of Augmentation:
✅ Improved validation accuracy from 89% to 93.92%  
✅ Reduced overfitting - training and validation curves align better  
✅ Increased recall for "with_mask" class from 0.87 to 0.9432  
✅ More stable and consistent loss curves

## 💻 Installation & Usage

### Prerequisites
```bash
pip install tensorflow keras numpy matplotlib scikit-learn
```

### Running the Model

1. **Upload Dataset:**
```python
from google.colab import files
uploaded = files.upload()
```

2. **Extract and Preprocess:**
```python
import zipfile
with zipfile.ZipFile("archive.zip", 'r') as zip_ref:
    zip_ref.extractall("face-mask-dataset")
```

3. **Train the Model:**
```python
# With data augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
model.fit(datagen.flow(X_train, y_train, batch_size=32), 
          validation_data=(X_val, y_val), 
          epochs=30)
```

4. **Evaluate:**
```python
score = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {score[1]:.4f}")
```

## 📊 Visualizations

The project includes:
- Training vs Validation Accuracy/Loss curves
- Confusion Matrix
- Sample predictions on test images
- Before/After augmentation comparison plots

## 🎓 Learning Outcomes

- Implemented LeNet-style CNN architecture from scratch
- Applied data augmentation to combat overfitting
- Achieved significant performance improvement through hyperparameter tuning
- Gained experience with real-world image classification problems
- Learned proper train/validation/test splitting techniques

## 🔮 Future Improvements

- [ ] Deploy as a web application using Flask/Streamlit
- [ ] Real-time video detection using OpenCV
- [ ] Try transfer learning with ResNet/VGG architectures
- [ ] Expand to multi-class detection (different mask types)
- [ ] Implement model quantization for mobile deployment

## 📝 License

This project is available for educational and portfolio purposes.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements!

## 📧 Contact

For questions or collaboration opportunities, please reach out via [your contact method].

---

**Note:** This project was developed as part of my machine learning portfolio to demonstrate practical CNN implementation and optimization techniques.
