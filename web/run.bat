@echo off
chcp 65001 >nul
title ASL手语识别系统
color 0A

echo.
echo ========================================
echo    ASL手语识别系统启动脚本
echo ========================================
echo.

:: 检查Python
echo [1/4] 检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ 错误: 未找到Python
    echo    请从 https://www.python.org/downloads/ 下载安装
    pause
    exit /b 1
)
python --version
echo ✅ Python已安装
echo.

:: 检查依赖包
echo [2/4] 检查依赖包...
pip show fastapi >nul 2>&1
if errorlevel 1 (
    echo ⚠️  依赖包未安装，正在安装...
    echo.
    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo ❌ 依赖包安装失败
        pause
        exit /b 1
    )
    echo ✅ 依赖包安装完成
) else (
    echo ✅ 依赖包已安装
)
echo.

:: 检查模型文件
echo [3/4] 检查模型文件...
if exist "asl_mlp.pth" (
    echo ✅ 模型文件存在
) else (
    echo ❌ 错误: 模型文件 asl_mlp.pth 不存在
    echo    请确保模型文件在项目根目录
    pause
    exit /b 1
)
echo.

:: 启动服务器
echo [4/4] 启动服务器...
echo ========================================
echo 服务器地址: http://localhost:8000
echo API文档: http://localhost:8000/docs
echo 按 Ctrl+C 停止服务器
echo ========================================
echo.

python model_api.py

:: 如果服务器异常退出
if errorlevel 1 (
    echo.
    echo ❌ 服务器启动失败
    echo    请检查错误信息
    pause
)
