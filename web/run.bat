@echo off
chcp 65001 >nul
cd C:\Users\lenovo\Desktop\介绍
:: 用清华镜像快速安装
pip install fastapi uvicorn torch numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
echo 正在运行 Python 脚本并打开网页...
echo ======================
pip show fastapi

pip show uvicorn

pip show torch
:: 运行 Python 脚本
python "py/fastapi_app.py"

:: 打开 index.html 网页（默认用系统浏览器）
start "" "index.html"

echo ======================
echo 操作完成！
pause >nul