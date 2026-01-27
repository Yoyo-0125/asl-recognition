"""
ASL手语识别API测试脚本
测试model_api.py的各个接口功能
"""
import requests
import json
import numpy as np

BASE_URL = "http://localhost:8000"


def test_health():
    """测试健康检查接口"""
    print("=" * 60)
    print("测试健康检查接口")
    print("=" * 60)
    
    try:
        response = requests.get(f"{BASE_URL}/api/health", timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ 服务器运行正常")
            print(f"状态: {result['status']}")
            print(f"模型已加载: {result['model_loaded']}")
            print(f"设备: {result['device']}")
        else:
            print(f"❌ 健康检查失败: {response.status_code}")
    
    except requests.exceptions.ConnectionError:
        print("❌ 连接失败: 请确保服务器正在运行")
        print("   运行命令: python model_api.py")
        return False
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        return False
    
    return True


def test_predict():
    """测试预测接口"""
    print("\n" + "=" * 60)
    print("测试预测接口")
    print("=" * 60)
    
    # 生成模拟的关键点数据
    keypoints = np.random.rand(21, 3).tolist()
    
    print(f"发送关键点数据: {len(keypoints)}个关键点")
    
    try:
        response = requests.post(
            f"{BASE_URL}/api/predict",
            json={"keypoints": keypoints},
            timeout=5
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ 预测成功!")
            print(f"识别结果: {result['prediction']}")
            print(f"置信度: {result['confidence']:.2%}")
            return True
        else:
            print(f"❌ 预测失败: {response.status_code}")
            print(f"错误信息: {response.text}")
            return False
    
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        return False


def test_labels():
    """测试获取标签列表"""
    print("\n" + "=" * 60)
    print("测试获取标签列表")
    print("=" * 60)
    
    try:
        response = requests.get(f"{BASE_URL}/api/labels", timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            labels = result['labels']
            print("✅ 获取成功!")
            print(f"支持的标签数量: {result['count']}")
            print(f"标签列表: {', '.join(labels)}")
            return True
        else:
            print(f"❌ 获取失败: {response.status_code}")
            return False
    
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        return False


def test_invalid_input():
    """测试无效输入处理"""
    print("\n" + "=" * 60)
    print("测试无效输入处理")
    print("=" * 60)
    
    tests_passed = 0
    
    # 测试1: 关键点数量错误
    print("\n[测试1] 关键点数量错误 (10个，应该是21个)")
    keypoints = np.random.rand(10, 3).tolist()
    
    try:
        response = requests.post(
            f"{BASE_URL}/api/predict",
            json={"keypoints": keypoints},
            timeout=5
        )
        
        if response.status_code == 400:
            print(f"✅ 正确拒绝: {response.json()['detail']}")
            tests_passed += 1
        else:
            print("❌ 应该返回400错误")
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
    
    # 测试2: 坐标维度错误
    print("\n[测试2] 坐标维度错误 (2维，应该是3维)")
    keypoints = [[0.5, 0.5] for _ in range(21)]
    
    try:
        response = requests.post(
            f"{BASE_URL}/api/predict",
            json={"keypoints": keypoints},
            timeout=5
        )
        
        if response.status_code == 400:
            print(f"✅ 正确拒绝: {response.json()['detail']}")
            tests_passed += 1
        else:
            print("❌ 应该返回400错误")
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
    
    print(f"\n通过测试: {tests_passed}/2")
    return tests_passed == 2


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("🧪 ASL手语识别API测试套件")
    print("=" * 60)
    print("请确保服务器正在运行: python model_api.py\n")
    
    results = []
    
    # 运行测试
    results.append(("健康检查", test_health()))
    
    if results[0][1]:  # 如果健康检查通过，继续其他测试
        results.append(("获取标签", test_labels()))
        results.append(("预测接口", test_predict()))
        results.append(("无效输入", test_invalid_input()))
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")
    
    print(f"\n总计: {passed}/{total} 测试通过")
    
    if passed == total:
        print("🎉 所有测试通过!")
    else:
        print("⚠️  部分测试失败，请检查服务器状态")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
