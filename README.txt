Hand Sign Recognition Project (Streamlit + MediaPipe + Flask)

============================================================

Overview:
---------
This project is a Hand Sign Recognition system that detects static American Sign Language (ASL) hand gestures (A-Z, excluding dynamic signs like J and Z) from webcam input. 
It uses MediaPipe for hand landmark detection, a trained machine learning model for gesture prediction, and a Streamlit web app for deployment.

The app allows:
- Start/Stop camera
- Start/Stop prediction (one prediction at a time)
- Real-time display of predicted sign

------------------------------------------------------------

Setup Instructions:
--------------------

1. Clone or download this project.

2. Create and activate a virtual environment:
    Windows:
        python -m venv venv
        venv\Scripts\activate
    Mac/Linux:
        python3 -m venv venv
        source venv/bin/activate

3. Install all project dependencies:
    pip install -r requirements.txt

4. Run the Streamlit app:
    streamlit run app.py

(Or if you are using Flask-based frontend version, run:)
    python app.py

------------------------------------------------------------

Dependencies:
-------------

- streamlit
- flask
- opencv-python
- mediapipe
- scikit-learn
- numpy
- joblib

(Already included in `requirements.txt`.)

------------------------------------------------------------

Project Structure:
------------------

- app.py         --> Flask backend server (for prediction)
- index.html     --> Frontend (camera access, prediction buttons)
- gesture_model.joblib  --> Trained machine learning model
- scaler.joblib          --> Scaler object for preprocessing
- requirements.txt --> All required libraries
- README.txt      --> This instruction file

------------------------------------------------------------

How Prediction Works:
----------------------

1. User starts camera.
2. User clicks "Start Prediction" button.
3. One webcam frame is captured and sent to the backend.
4. The backend detects hand landmarks using MediaPipe.
5. The pre-trained model predicts the gesture based on the landmarks.
6. The result is shown on the frontend.
7. Prediction is done one at a time for better accuracy.

------------------------------------------------------------

Important Notes:
----------------

- Make sure your webcam is connected and working.
- Always start the camera first before clicking "Start Prediction".
- To avoid confusion in prediction, keep your hand steady until the prediction is shown.
- If you face any 'No hand detected' error, adjust your hand properly inside the frame.

------------------------------------------------------------

Credits:
--------

Developed by [Your Name]
Using:
- Flask
- Streamlit
- MediaPipe
- OpenCV
- scikit-learn
