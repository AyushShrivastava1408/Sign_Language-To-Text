# Sign Language to Text (Real-Time Detection)
This project detects American Sign Language (ASL) hand gestures in real time and converts them into text.
A custom dataset is used for training the model, and a CNN-based classifier performs the predictions.

# Project Structure
model/          → Trained CNN model files  
static/         → CSS, JS, images  
templates/      → HTML templates for UI  
train/          → Training dataset (A–Z + special signs)  
test/           → Testing dataset  
app.py          → Main Flask application  
train_model.py  → Script to train the model  
check_data.py   → Utility script to validate dataset  
requirements.txt → Required Python libraries

# Dataset
The dataset contains labeled images of ASL hand signs.
Training Dataset:Images used to train the CNN
Testing Dataset: Images used to evaluate model accuracy

# Model Training
Run the following command to train the CNN model:  python train_model.py
The trained model will be saved inside the model/ folder automatically.

# Demo
YouTube Demo: https://www.youtube.com/watch?v=aU5-8XJrxwY&t=2s