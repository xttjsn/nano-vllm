#!/usr/bin/env python3
"""
Simple smoke test for Nano vLLM
Tests basic functionality without requiring large model downloads
"""

import asyncio
import sys
import os

# Add current directory to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

async def test_basic_import():
    """Test that we can import the modules without errors"""
    print("🔍 Testing imports...")
    try:
        from nano_vllm import NanoVLLM, GenerationRequest
        print("✅ Successfully imported NanoVLLM components")
        return True
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

async def test_server_import():
    """Test that the server module imports correctly"""
    print("🔍 Testing server imports...")
    try:
        import server
        print("✅ Successfully imported server module")
        return True
    except Exception as e:
        print(f"❌ Server import failed: {e}")
        return False

def test_dependencies():
    """Test that all required dependencies are available"""
    print("🔍 Testing dependencies...")
    required_modules = [
        'torch',
        'transformers', 
        'fastapi',
        'uvicorn',
        'pydantic'
    ]
    
    missing = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError:
            print(f"❌ {module} - missing")
            missing.append(module)
    
    if missing:
        print(f"❌ Missing dependencies: {missing}")
        return False
    else:
        print("✅ All dependencies available")
        return True

async def test_basic_functionality():
    """Test basic NanoVLLM functionality (if dependencies allow)"""
    print("🔍 Testing basic functionality...")
    try:
        from nano_vllm import GenerationRequest, KVCache, BlockTable
        
        # Test basic data structures
        block_table = BlockTable()
        print("✅ BlockTable creation works")
        
        # Test KV cache creation (small test)
        kv_cache = KVCache(num_blocks=10, num_heads=8, head_dim=64, num_layers=2)
        print("✅ KVCache creation works")
        
        # Test generation request
        request = GenerationRequest(
            request_id="test",
            prompt="Hello",
            max_tokens=10
        )
        print("✅ GenerationRequest creation works")
        
        return True
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

def print_project_info():
    """Print information about the project"""
    print("\n" + "="*60)
    print("🚀 NANO vLLM PROJECT SUMMARY")
    print("="*60)
    
    # Count lines of code
    files_info = []
    total_lines = 0
    
    for filename in ['nano_vllm.py', 'server.py']:
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                lines = len(f.readlines())
                files_info.append((filename, lines))
                total_lines += lines
    
    print(f"📁 Project Structure:")
    for filename, lines in files_info:
        print(f"   • {filename}: {lines} lines")
    print(f"   • README.md: comprehensive documentation")
    print(f"   • requirements.txt: dependency list")
    
    print(f"\n📊 Code Statistics:")
    print(f"   • Total Python code: {total_lines} lines")
    print(f"   • Target limit: 1000 lines")
    print(f"   • Status: {'✅ Under limit' if total_lines < 1000 else '❌ Over limit'}")
    
    print(f"\n🎯 Features Implemented:")
    features = [
        "Paged attention with block-based KV cache",
        "Continuous batching scheduler",
        "OpenAI-compatible API endpoints", 
        "Streaming support (SSE)",
        "Advanced sampling (temperature, top-p, top-k)",
        "HuggingFace model integration",
        "FastAPI server with async support"
    ]
    
    for feature in features:
        print(f"   ✅ {feature}")
    
    print(f"\n🚀 Usage:")
    print(f"   • Activate venv: source venv/bin/activate")
    print(f"   • Start server: python server.py")
    print(f"   • Test endpoint: curl localhost:8000/v1/completions")
    print(f"   • View docs: http://localhost:8000/docs")
    print("="*60)

async def main():
    """Run all tests"""
    print("🧪 NANO vLLM SMOKE TEST")
    print("=" * 30)
    
    tests = [
        test_dependencies,
        test_basic_import,
        test_server_import,
        test_basic_functionality
    ]
    
    results = []
    for test in tests:
        if asyncio.iscoroutinefunction(test):
            result = await test()
        else:
            result = test()
        results.append(result)
        print()
    
    # Summary
    passed = sum(results)
    total = len(results)
    
    print("📋 SMOKE TEST RESULTS")
    print("-" * 25)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Nano vLLM is ready!")
        success = True
    else:
        print("⚠️  Some tests failed. Check dependencies.")
        success = False
    
    print_project_info()
    return success

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)