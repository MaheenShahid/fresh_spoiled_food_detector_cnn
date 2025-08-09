import numpy as np
import tensorflow as tf
from keras.models import load_model
from keras.preprocessing import image
import os

model = load_model("best_model.keras")
class_names = ['fresh_bread', 'fresh_dairy', 'fresh_fruits', 'fresh_vegetables',
               'spoiled_bread', 'spoiled_dairy', 'spoiled_fruits', 'spoiled_vegetables']

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    print(f"Prediction: {predicted_class}")
    return predicted_class

# Example usage
# predict_image("sample.jpg")
