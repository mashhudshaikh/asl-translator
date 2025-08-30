import os
import pickle

import mediapipe as mp
import cv2


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

DATA_DIR = './data'

data = []
labels = []
skipped_images = 0

for dir_ in sorted(os.listdir(DATA_DIR)):
    if dir_.startswith('.'):
        continue  # Skip hidden folders like .DS_Store

    folder_path = os.path.join(DATA_DIR, dir_)
    for img_path in sorted(os.listdir(folder_path)):
        if img_path.startswith('.'):
            continue  # Skip hidden/system files

        data_aux = []
        x_ = []
        y_ = []

        img = cv2.imread(os.path.join(folder_path, img_path))
        if img is None:
            skipped_images += 1
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                for lm in hand_landmarks.landmark:
                    x_.append(lm.x)
                    y_.append(lm.y)

                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x - min(x_))
                    data_aux.append(lm.y - min(y_))

            data.append(data_aux)
            labels.append(dir_)
        else:
            skipped_images += 1

# Save the processed dataset
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print(f"✅ Dataset created. Total samples: {len(data)} | Skipped images: {skipped_images}")
