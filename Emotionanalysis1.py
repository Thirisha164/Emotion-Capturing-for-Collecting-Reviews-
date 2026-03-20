import cv2
import numpy as np
import pandas as pd
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Paths to your training and validation datasets
train_data_path = r"C:/Users/sakth/Downloads/emotion detection/images/train"
val_data_path = r"C:/Users/sakth/Downloads/emotion detection/images/validation"


# Load the dataset
def load_data(data_path):
    X = []
    y = []

    for emotion in os.listdir(data_path):
        emotion_path = os.path.join(data_path, emotion)

        if os.path.isdir(emotion_path):
            for img_name in os.listdir(emotion_path):
                img_path = os.path.join(emotion_path, img_name)

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is not None:
                    img_resized = cv2.resize(img, (48, 48))
                    X.append(img_resized.flatten())
                    y.append(emotion)

    return np.array(X), np.array(y)


# Load training and validation datasets
X_train, y_train = load_data(train_data_path)
X_val, y_val = load_data(val_data_path)

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

# Train the k-NN classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Validate the model
y_pred = knn.predict(X_val)

print("Classification Report for Validation Set:")
print(classification_report(y_val, y_pred))


# Start webcam for emotion detection
def detect_emotion_in_webcam():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Preprocess the frame
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized_frame = cv2.resize(gray_frame, (48, 48)).flatten().reshape(1, -1)

        # Predict the emotion
        if knn:
            emotion_prediction = knn.predict(resized_frame)
            emotion_label = emotion_prediction[0]

            # Display the emotion on the frame
            cv2.putText(
                frame,
                emotion_label,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

        # Show the frame
        cv2.imshow("Webcam Emotion Detection", frame)

        # Break loop on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# Run emotion detection
detect_emotion_in_webcam()