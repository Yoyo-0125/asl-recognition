"""
项目完整性检查脚本
检查所有必需的文件和配置是否正确
"""
import os
import sys

def check_file(filename, required=True):
    """检查文件是否存在"""
    exists = os.path.exists(filename)
    status = "✅" if exists else ("❌" if required else "⚠️")
    req_text = "(必需)" if required else "(可选)"
    print(f"{status} {filename} {req_text}")
    return exists

def check_python_version():
    """检查Python版本"""
    version = sys.version_info
    print(f"\nPython版本: {version.major}.{version.minor}.{version.micro}")
    if version.major >= 3 and version.minor >= 9:
        print("✅ Python版本符合要求 (>= 3.9)")
        return True
    else:
        print("❌ Python版本过低，建议使用3.9+")
        return False

def check_imports():
    """检查必需的Python包"""
    print("\n检查Python依赖包:")
    packages = {
        'torch': '深度学习框架',
        'fastapi': 'Web框架',
        'uvicorn': 'ASGI服务器',
        'numpy': '数值计算',
        'pydantic': '数据验证'
    }
    
    all_installed = True
    for package, description in packages.items():
        try:
            __import__(package)
            print(f"✅ {package} - {description}")
        except ImportError:
            print(f"❌ {package} - {description} (未安装)")
            all_installed = False
    
    return all_installed

def main():
    """主函数"""
    print("=" * 60)
    print("🔍 ASL手语识别项目完整性检查")
    print("=" * 60)
    
    # 检查Python版本
    python_ok = check_python_version()
    
    # 检查核心文件
    print("\n检查核心文件:")
    core_files = [
        ('model_api.py', True),
        ('asl_mlp.pth', True),
        ('requirements.txt', True),
        ('README.md', True),
    ]
    
    core_ok = all(check_file(f, req) for f, req in core_files)
    
    # 检查网页文件
    print("\n检查网页文件:")
    web_files = [
        ('index.html', True),
        ('index_use.html', True),
        ('style2.css', True),
        ('index_project.html', False),
        ('index_video.html', False),
        ('index_group.html', False),
        ('index_contact.html', False),
    ]
    
    web_ok = all(check_file(f, req) for f, req in web_files if req)
    
    # 检查配置文件
    print("\n检查配置文件:")
    config_files = [
        ('.gitignore', False),
        ('run.bat', False),
    ]
    
    for f, req in config_files:
        check_file(f, req)
    
    # 检查测试文件
    print("\n检查测试文件:")
    check_file('test_api.py', False)
    
    # 检查依赖包
    deps_ok = check_imports()
    
    # 总结
    print("\n" + "=" * 60)
    print("检查总结:")
    print("=" * 60)
    
    if python_ok and core_ok and web_ok and deps_ok:
        print("✅ 所有检查通过！项目可以正常运行")
        print("\n启动方法:")
        print("  python model_api.py")
        print("  或运行: run.bat")
        return 0
    else:
        print("❌ 发现问题，请解决后再运行")
        if not python_ok:
            print("  - Python版本需要3.9+")
        if not core_ok:
            print("  - 缺少核心文件")
        if not web_ok:
            print("  - 缺少必需的网页文件")
        if not deps_ok:
            print("  - 缺少Python依赖包")
            print("  运行: pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    exit(main())
