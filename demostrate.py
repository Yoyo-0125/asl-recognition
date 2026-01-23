import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

torch.cuda.is_available()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def keypoints_transform(keypoints):
    kp_matrix = torch.tensor(keypoints, dtype=torch.float32).reshape(21, 3)
    wrist = kp_matrix[0].clone()
    kp_matrix -= wrist
    max_val = torch.max(torch.abs(kp_matrix))
    if max_val > 0:
        kp_matrix /= max_val
        
    return kp_matrix.flatten()


class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(63, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 29)
        # self.bn = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(0.6)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

if __name__ == "__main__":
    model = MLP().to(device)
    model.load_state_dict(torch.load("asl_mlp.pth"))
    model.eval()


    labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', \
            'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space']

    cap = cv2.VideoCapture(0)

    mp_draw = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            keypoints = []
            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
                
            keypoints = keypoints_transform(keypoints).unsqueeze(0).to(device)
            with torch.no_grad():
                res = model(keypoints)
                predicted_class = torch.argmax(res, dim=1).item()
                # 确保 predicted_class 在有效范围内
                predicted_class = max(0, min(predicted_class, len(labels) - 1))
                predicted_label = labels[predicted_class]
                confidence = torch.softmax(res, dim=1)[0][predicted_class].item()
                cv2.putText(frame, f'Prediction: {predicted_label} ({confidence:.2f})', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
            
            for hand_landmarks in results.multi_hand_landmarks:
                h, w, c = frame.shape
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                x_list = []
                y_list = []
                for lm in hand_landmarks.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    x_list.append(cx)
                    y_list.append(cy)

                x_min, x_max = min(x_list), max(x_list)
                y_min, y_max = min(y_list), max(y_list)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0,255,0), 2)

        
        cv2.imshow("Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()