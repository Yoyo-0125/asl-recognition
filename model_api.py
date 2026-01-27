import os
import torch
import torch.nn as nn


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

class ASLPredictor:
    def __init__(self):
        torch.cuda.is_available()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MLP().to(self.device)
        self.model.load_state_dict(torch.load("asl_mlp.pth"))
        self.model.eval()
        self.labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', \
            'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space']

    def predict(self, keypoints):
        keypoints = self.keypoints_transform(keypoints)
        with torch.no_grad():
            output = self.model(keypoints)
            predicted_class = torch.argmax(output, dim=1).item()
            predicted_label = self.labels[predicted_class]
            confidence = torch.softmax(output, dim=1)[0][predicted_class].item()
            return {"prediction": predicted_label, "confidence": confidence}

    def keypoints_transform(keypoints):
        kp_matrix = torch.tensor(keypoints, dtype=torch.float32).reshape(21, 3)
        wrist = kp_matrix[0].clone()
        kp_matrix -= wrist
        max_val = torch.max(torch.abs(kp_matrix))
        if max_val > 0:
            kp_matrix /= max_val
           
        return kp_matrix.flatten()



from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    keypoints = data["keypoints"]
    
    asl_predictor = ASLPredictor()
    output = asl_predictor.predict(keypoints)
    return output