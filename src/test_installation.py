"""
测试安装脚本 - 验证所有依赖是否正确安装
"""
import sys


def test_imports():
    """测试所有必要的包是否可以导入"""
    
    print("\n" + "="*70)
    print("🔍 Testing Package Installation")
    print("="*70 + "\n")
    
    packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('torchattacks', 'TorchAttacks'),
        ('numpy', 'NumPy'),
        ('sklearn', 'scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('tqdm', 'tqdm'),
        ('pandas', 'Pandas'),
    ]
    
    failed = []
    
    for package, name in packages:
        try:
            __import__(package)
            print(f"✅ {name:<20} - OK")
        except ImportError as e:
            print(f"❌ {name:<20} - FAILED")
            failed.append(name)
    
    print("\n" + "="*70)
    
    if failed:
        print(f"❌ Installation incomplete! Failed packages: {', '.join(failed)}")
        print("="*70)
        print("\nPlease install missing packages:")
        print("  pip install -r requirements.txt")
        print("="*70 + "\n")
        return False
    else:
        print("✅ All packages installed successfully!")
        print("="*70 + "\n")
        return True


def test_cuda():
    """测试 CUDA 是否可用"""
    import torch
    
    print("="*70)
    print("🔍 Testing CUDA Availability")
    print("="*70 + "\n")
    
    if torch.cuda.is_available():
        print(f"✅ CUDA is available!")
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   Number of GPUs: {torch.cuda.device_count()}")
    else:
        print("⚠️  CUDA is not available - will use CPU")
        print("   (Training will be slower but still functional)")
    
    print("="*70 + "\n")


def test_modules():
    """测试项目模块是否可以导入"""
    
    print("="*70)
    print("🔍 Testing Project Modules")
    print("="*70 + "\n")
    
    modules = [
        'models.classifier',
        'models.feature_extractor',
        'attacks.generate_adv',
        'detector.build_detector',
        'utils.hooks',
        'utils.visualization',
    ]
    
    failed = []
    
    for module in modules:
        try:
            __import__(module)
            print(f"✅ {module:<30} - OK")
        except Exception as e:
            print(f"❌ {module:<30} - FAILED: {str(e)}")
            failed.append(module)
    
    print("\n" + "="*70)
    
    if failed:
        print(f"❌ Some modules failed to import!")
        print("="*70 + "\n")
        return False
    else:
        print("✅ All project modules imported successfully!")
        print("="*70 + "\n")
        return True


def test_model_creation():
    """测试是否可以创建模型"""
    
    print("="*70)
    print("🔍 Testing Model Creation")
    print("="*70 + "\n")
    
    try:
        import torch
        from models.classifier import create_model
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = create_model(num_classes=10, device=device)
        
        # 测试前向传播
        dummy_input = torch.randn(2, 3, 32, 32).to(device)
        with torch.no_grad():
            output = model(dummy_input)
        
        assert output.shape == (2, 10), "Output shape mismatch"
        
        print("✅ Model creation and forward pass - OK")
        print(f"   Device: {device}")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        
        print("="*70 + "\n")
        return True
        
    except Exception as e:
        print(f"❌ Model creation failed: {str(e)}")
        print("="*70 + "\n")
        return False


def main():
    """主测试流程"""
    
    print("\n" + "🎯"*35)
    print("Adversarial Detection System - Installation Test")
    print("🎯"*35 + "\n")
    
    # 测试包安装
    packages_ok = test_imports()
    
    if not packages_ok:
        print("\n⚠️  Please install required packages first!")
        sys.exit(1)
    
    # 测试 CUDA
    test_cuda()
    
    # 测试项目模块
    modules_ok = test_modules()
    
    # 测试模型创建
    model_ok = test_model_creation()
    
    # 总结
    print("\n" + "="*70)
    print("📊 Test Summary")
    print("="*70)
    print(f"Packages:        {'✅ PASS' if packages_ok else '❌ FAIL'}")
    print(f"Project Modules: {'✅ PASS' if modules_ok else '❌ FAIL'}")
    print(f"Model Creation:  {'✅ PASS' if model_ok else '❌ FAIL'}")
    print("="*70)
    
    if packages_ok and modules_ok and model_ok:
        print("\n🎉 All tests passed! You're ready to go!")
        print("\nNext steps:")
        print("  1. Run quick demo:  python quick_demo.py")
        print("  2. Run full pipeline: python run_pipeline.py --help")
        print("  3. Read documentation: README.md")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
    
    print("="*70 + "\n")


if __name__ == '__main__':
    main()




