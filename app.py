# app.py
# Flask web app to detect human emotions from images
import os
import cv2
import numpy as np
import sqlite3
from datetime import datetime
from tensorflow.keras.models import load_model
from flask import Flask, render_template, request

app = Flask(__name__)
model = load_model('trained_models/emotion_model.h5')

# Ensure database exists
os.makedirs('database', exist_ok=True)
conn = sqlite3.connect('database/users.db', check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    image_path TEXT,
    emotion TEXT,
    timestamp TEXT
)''')
conn.commit()

# Emotion labels (adjust as per your dataset)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    name = request.form['name']
    file = request.files['image']
    if not file:
        return "No file uploaded."

    path = f'static/{file.filename}'
    file.save(path)

    # Load and preprocess image
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (48, 48))
    img = img / 255.0
    img = np.reshape(img, (1, 48, 48, 1))

    prediction = model.predict(img)
    emotion = emotion_labels[np.argmax(prediction)]

    # Save to database
    cursor.execute("INSERT INTO users (name, image_path, emotion, timestamp) VALUES (?, ?, ?, ?)",
                   (name, path, emotion, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()

    return render_template('result.html', name=name, emotion=emotion, image_path=path)

if __name__ == '__main__':
    app.run(debug=True)
