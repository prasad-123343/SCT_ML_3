# Cat vs Dog Classification using SVM

## 📌 Project Overview
This project uses **Support Vector Machine (SVM)** to classify images of cats and dogs.  
The dataset is organized into `training_set` and `test_set`.

## 🚀 Steps
1. Images are resized to 64×64 pixels.
2. Flattened into feature vectors.
3. Standardized using `StandardScaler`.
4. Classified using SVM (linear & RBF kernels).

## 📊 Results
- Training Accuracy: ~54% (linear kernel, raw pixels)
- Test accuracy is slightly above random guessing.
- Improvements: HOG features, CNN embeddings, deep learning.

## 🛠 Requirements
Install dependencies with:
```bash
pip install -r requirements.txt
