import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


IMG_SIZE = 64
CAT_DIR = "data/training_set/training_set/cats"
DOG_DIR = "data/training_set/training_set/dogs"
TEST_CAT_DIR = "data/test_set/test_set/cats"
TEST_DOG_DIR = "data/test_set/test_set/dogs"


def load_images(cat_dir, dog_dir, img_size, limit=1000):
    X, y = [], []
    
    # Load cats
    for img_name in os.listdir(cat_dir)[:limit]:
        img = cv2.imread(os.path.join(cat_dir, img_name))
        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            X.append(img.flatten())
            y.append(0)  # 0 for Cat
    
    # Load dogs
    for img_name in os.listdir(dog_dir)[:limit]:
        img = cv2.imread(os.path.join(dog_dir, img_name))
        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            X.append(img.flatten())
            y.append(1)  # 1 for Dog
    
    return np.array(X), np.array(y)

print("Loading images...")
X, y = load_images(CAT_DIR, DOG_DIR, IMG_SIZE)
print(f"Dataset loaded: {X.shape}, Labels: {y.shape}")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


print("Training SVM model...")
model = SVC(kernel='linear', C=1.0)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))


def predict_image(path):
    img = cv2.imread(path)
    if img is None:
        return "Invalid image path!"
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).flatten()
    img = scaler.transform([img])
    pred = model.predict(img)
    return "Dog" if pred[0] == 1 else "Cat"

# Test with an image from test_set
test_image_path = os.path.join(TEST_CAT_DIR, os.listdir(TEST_CAT_DIR)[0])  # first cat image
if os.path.exists(test_image_path):
    print(f"Prediction for {test_image_path}: {predict_image(test_image_path)}")
else:
    print("Test image not found! Please check the path.")
