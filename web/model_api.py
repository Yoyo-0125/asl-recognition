"""
ASL手语识别API服务器
提供手语关键点识别服务
"""
import os
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List


class MLP(nn.Module):
    """多层感知机模型"""
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(63, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 29)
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
    """ASL手语预测器"""
    def __init__(self, model_path="asl_mlp.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MLP().to(self.device)
        
        # 加载模型权重
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.eval()
        
        self.labels = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 
            'del', 'nothing', 'space'
        ]

    def predict(self, keypoints):
        """预测手语字母"""
        keypoints_tensor = self.keypoints_transform(keypoints)
        with torch.no_grad():
            output = self.model(keypoints_tensor)
            predicted_class = torch.argmax(output, dim=1).item()
            predicted_label = self.labels[predicted_class]
            confidence = torch.softmax(output, dim=1)[0][predicted_class].item()
            return {
                "prediction": predicted_label, 
                "confidence": float(confidence)
            }

    def keypoints_transform(self, keypoints):
        """转换关键点数据为模型输入格式"""
        kp_matrix = torch.tensor(keypoints, dtype=torch.float32).reshape(21, 3)
        
        # 以手腕为原点进行归一化
        wrist = kp_matrix[0].clone()
        kp_matrix -= wrist
        
        # 缩放到[-1, 1]范围
        max_val = torch.max(torch.abs(kp_matrix))
        if max_val > 0:
            kp_matrix /= max_val
        
        return kp_matrix.flatten().unsqueeze(0).to(self.device)


# FastAPI应用
app = FastAPI(
    title="ASL手语识别API",
    description="基于MediaPipe和深度学习的ASL手语识别系统",
    version="1.0.0"
)

# CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局模型实例
asl_predictor = None


@app.on_event("startup")
async def startup_event():
    """启动时加载模型"""
    global asl_predictor
    print("=" * 50)
    print("正在加载ASL手语识别模型...")
    try:
        asl_predictor = ASLPredictor()
        print("✅ 模型加载完成！")
        print(f"设备: {asl_predictor.device}")
        print(f"支持的标签: {len(asl_predictor.labels)}个")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        raise
    print("=" * 50)


class PredictRequest(BaseModel):
    """预测请求模型"""
    keypoints: List[List[float]]


@app.get("/")
async def root():
    """返回主页"""
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"message": "ASL手语识别API", "docs": "/docs"}


@app.get("/index_use.html")
async def get_use_page():
    """返回手语识别页面"""
    print('GET INDEX.HTML')
    return FileResponse("index_use.html")


@app.post("/api/predict")
async def predict(request: PredictRequest):
    print('!!!!!!!!!!!!!!!!!!!!!')
    """
    接收关键点并返回预测结果
    
    参数:
        keypoints: 21x3的关键点数组 [[x,y,z], ...]
    
    返回:
        prediction: 识别的字母
        confidence: 置信度 (0-1)
    """
    try:
        if asl_predictor is None:
            raise HTTPException(status_code=500, detail="模型未加载")
        
        keypoints = request.keypoints
        
        # 验证关键点格式
        if len(keypoints) != 21:
            raise HTTPException(
                status_code=400,
                detail=f"需要21个关键点，收到{len(keypoints)}个"
            )
        
        for i, kp in enumerate(keypoints):
            if len(kp) != 3:
                raise HTTPException(
                    status_code=400,
                    detail=f"关键点{i}应该有3个坐标(x,y,z)，收到{len(kp)}个"
                )
        
        # 预测
        result = asl_predictor.predict(keypoints)
        print(result)
        return result
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@app.get("/api/labels")
async def get_labels():
    """获取所有支持的手语标签"""
    if asl_predictor is None:
        raise HTTPException(status_code=500, detail="模型未加载")
    return {"labels": asl_predictor.labels, "count": len(asl_predictor.labels)}


@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "model_loaded": asl_predictor is not None,
        "device": str(asl_predictor.device) if asl_predictor else None
    }


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 50)
    print("🖐️  ASL手语识别服务器")
    print("=" * 50)
    print("服务器地址: http://localhost:8000")
    print("API文档: http://localhost:8000/docs")
    print("按 Ctrl+C 停止服务器")
    print("=" * 50 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)