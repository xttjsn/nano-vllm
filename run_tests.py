#!/usr/bin/env python3
"""
Quick test runner for Nano vLLM
Runs basic functionality tests without requiring full model downloads
"""

import sys
import os
import subprocess
import time

def run_command(cmd, timeout=60):
    """Run a command with timeout"""
    try:
        result = subprocess.run(
            cmd, 
            shell=True, 
            capture_output=True, 
            text=True, 
            timeout=timeout,
            cwd='/home/xtt/githubProjects/nano-vllm'
        )
        return result.returncode == 0, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return False, "", "Command timed out"
    except Exception as e:
        return False, "", str(e)

def check_dependencies():
    """Check if required dependencies are available"""
    print("🔍 Checking dependencies...")
    
    # Check if venv is setup
    success, stdout, stderr = run_command("source venv/bin/activate && python -c 'import torch; print(torch.__version__)'")
    if success:
        print(f"✅ PyTorch available: {stdout.strip()}")
        return True
    else:
        print(f"❌ PyTorch not available: {stderr}")
        return False

def run_simple_tests():
    """Run our simple test suite"""
    print("🧪 Running simple tests...")
    
    success, stdout, stderr = run_command("source venv/bin/activate && python test_simple.py", timeout=120)
    
    if success:
        print("✅ Simple tests passed!")
        print(stdout[-500:])  # Show last 500 chars
        return True
    else:
        print("❌ Simple tests failed!")
        print("STDOUT:", stdout[-300:])
        print("STDERR:", stderr[-300:])
        return False

def test_imports():
    """Test that we can import our modules"""
    print("📦 Testing imports...")
    
    success, stdout, stderr = run_command(
        "source venv/bin/activate && python -c 'from nano_vllm import NanoVLLM; from server import app; print(\"✅ Imports successful\")'",
        timeout=30
    )
    
    if success:
        print("✅ Module imports successful!")
        return True
    else:
        print("❌ Import failed!")
        print("STDERR:", stderr)
        return False

def test_basic_server():
    """Test that the server can start and respond"""
    print("🌐 Testing server startup...")
    
    # Start server in background
    server_process = subprocess.Popen(
        "cd /home/xtt/githubProjects/nano-vllm && source venv/bin/activate && timeout 30 python server.py",
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    # Give it time to start
    time.sleep(10)
    
    # Test health endpoint
    success, stdout, stderr = run_command("curl -f http://localhost:8000/ || echo 'curl failed'", timeout=10)
    
    # Clean up
    server_process.terminate()
    server_process.wait()
    
    if "nano vllm" in stdout.lower() or "running" in stdout.lower():
        print("✅ Server test passed!")
        return True
    else:
        print("❌ Server test failed!")
        print("Response:", stdout)
        return False

def main():
    """Run all tests"""
    print("🚀 NANO vLLM TEST RUNNER")
    print("=" * 40)
    
    tests = [
        ("Dependencies", check_dependencies),
        ("Imports", test_imports),
        ("Simple Tests", run_simple_tests),
        ("Server", test_basic_server)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        try:
            result = test_func()
            results.append(result)
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append(False)
        print()
    
    # Summary
    passed = sum(results)
    total = len(results)
    
    print("=" * 40)
    print("📊 TEST SUMMARY")
    print(f"Passed: {passed}/{total}")
    
    for i, (test_name, _) in enumerate(tests):
        status = "✅" if results[i] else "❌"
        print(f"{status} {test_name}")
    
    if passed == total:
        print("\n🎉 All tests passed! Ready for containerization!")
        return True
    else:
        print(f"\n⚠️  {total - passed} tests failed. Check dependencies.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)