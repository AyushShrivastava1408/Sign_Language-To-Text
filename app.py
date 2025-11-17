from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)

# -------------------------
# 1️⃣ Load Model Safely 
# -------------------------
model_path = os.path.join("model", "model_asl.h5")
model = load_model(model_path)
print("Model loaded successfully:", model_path)

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

camera = cv2.VideoCapture(0)

# Global variables for the prediction text API
current_prediction = "Waiting..."
current_confidence = 0.0


# -------------------------
# 2️⃣ Video Processing
# -------------------------
def gen_frames():
    global current_prediction, current_confidence

    while True:
        success, frame = camera.read()
        if not success:
            break

        # ROI on LEFT side of the screen
        h, w = frame.shape[:2]
        box_size = 250
        x1 = 50               # LEFT SIDE POSITION
        y1 = 50
        x2 = 50 + box_size
        y2 = 50 + box_size

        roi = frame[y1:y2, x1:x2]

        # Preprocess ROI
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64))
        gray = gray.reshape(1, 64, 64, 1) / 255.0

        # Model prediction
        pred = model.predict(gray, verbose=0)
        index = np.argmax(pred)
        confidence = float(np.max(pred))

        letter = labels[index]

        current_prediction = letter
        current_confidence = round(confidence, 2)

        # Draw prediction ABOVE the box
        cv2.putText(frame, letter, (x1 + 80, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # Draw GREEN box (LEFT SIDE)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# -------------------------
# 3️⃣ Routes
# -------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict_text')
def predict_text():
    return jsonify({
        "prediction": current_prediction,
        "confidence": current_confidence
    })


@app.route('/video')
def video():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# -------------------------
# 4️⃣ Start App
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
