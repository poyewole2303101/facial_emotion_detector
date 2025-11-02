# model.py
# Oyewole Praise – Emotion Detection Model Training Script

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def train_emotion_model():
    # Simple CNN architecture
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(7, activation='softmax')  # 7 emotion classes
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Data (placeholder - you can replace with actual dataset)
    datagen = ImageDataGenerator(rescale=1./255)
    # Replace with your dataset directories
    # train_generator = datagen.flow_from_directory('data/train', target_size=(48,48), color_mode='grayscale', class_mode='categorical')
    # val_generator = datagen.flow_from_directory('data/val', target_size=(48,48), color_mode='grayscale', class_mode='categorical')

    # For demonstration:
    print("Model compiled successfully! (Training skipped for brevity)")
    
    os.makedirs('trained_models', exist_ok=True)
    model.save('trained_models/emotion_model.h5')
    print("Model saved to trained_models/emotion_model.h5")

if __name__ == "__main__":
    train_emotion_model()
