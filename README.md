# 🥗 Fresh Food Quality Detector using CNN + Streamlit

A Deep Learning-based image classifier that detects **fresh** vs **spoiled** food across multiple categories using **Convolutional Neural Networks (CNN)** and **Transfer Learning (MobileNetV2)**. The project includes a full **Streamlit web app** to make real-time predictions from uploaded food images.

---

## 📂 Categories Covered

The model classifies food images into the following **8 categories**:

- ✅ fresh_fruits  
- ✅ fresh_vegetables  
- ✅ fresh_bread  
- ✅ fresh_dairy  
- ❌ spoiled_fruits  
- ❌ spoiled_vegetables  
- ❌ spoiled_bread  
- ❌ spoiled_dairy  

---

## 🧠 Model Overview

- **Architecture**: `MobileNetV2` (a CNN architecture pre-trained on ImageNet)
- **Approach**: Transfer Learning
- **Custom Layers**: GlobalAveragePooling → Dropout → Dense (Softmax)
- **Optimizer**: Adam (`lr=1e-4`)
- **Loss**: Categorical Crossentropy
- **Image Size**: `128x128`
- **Framework**: TensorFlow/Keras

---

## 📊 Model Performance

- Accuracy: ~**70–80%** on validation set
- Evaluation: Classification Report + Confusion Matrix
- Balanced training with class weights and data augmentation

---

## 🌐 Streamlit Web App

This project includes a **Streamlit web app** to let users upload food images and get predictions without any coding.

## Dataset

This project uses a custom dataset of fresh vs spoiled food images across eight categories:

- Fresh Fruits  
- Spoiled Fruits  
- Fresh Vegetables  
- Spoiled Vegetables  
- Fresh Bread  
- Spoiled Bread  
- Fresh Dairy  
- Spoiled Dairy  

Download the dataset from Kaggle:  
[Fresh and Spoiled Food Image Dataset](kagglecomdatasetsmaheen00shahidfresh-and-spoiled-food-image-dataset/data)


### 🎮 How it works:
- Drag & drop or upload an image
- The app automatically preprocesses the image
- The model predicts the food category (e.g., `spoiled_bread`)
- You get the prediction + confidence score instantly

### 📦 To run the app:

```bash
streamlit run app.py
