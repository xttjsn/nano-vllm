#!/usr/bin/env python3
"""
Simple test suite for Nano vLLM that doesn't require model downloads
Tests core functionality with mocked dependencies
"""

import sys
import os
import unittest
from unittest.mock import Mock, patch, MagicMock
import torch
import numpy as np

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import after path setup
from nano_vllm import (
    KVCache, BlockTable, Sampler, GenerationRequest, SequenceGroup, 
    BatchScheduler, BLOCK_SIZE
)


class TestBasicFunctionality(unittest.TestCase):
    """Test core functionality without GPU or model dependencies"""

    def setUp(self):
        """Set up test fixtures"""
        # Use CPU for testing if CUDA not available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def test_kv_cache_creation(self):
        """Test KV cache can be created"""
        with patch('torch.zeros') as mock_zeros:
            mock_zeros.return_value = torch.zeros(2, 2, 10, 8, 16, 64)
            
            kv_cache = KVCache(10, 8, 64, 2)
            
            self.assertEqual(kv_cache.num_blocks, 10)
            self.assertEqual(kv_cache.num_heads, 8)
            self.assertEqual(kv_cache.head_dim, 64)
            self.assertEqual(len(kv_cache.free_blocks), 10)

    def test_block_table_operations(self):
        """Test block table operations"""
        table = BlockTable()
        
        # Test empty table
        self.assertEqual(table.num_blocks(), 0)
        self.assertIsNone(table.get_physical_block(0))
        
        # Test allocation
        table.allocate_block(5)
        table.allocate_block(10)
        
        self.assertEqual(table.num_blocks(), 2)
        self.assertEqual(table.get_physical_block(0), 5)
        self.assertEqual(table.get_physical_block(1), 10)

    def test_sampler_temperature_zero(self):
        """Test sampler with temperature=0 (deterministic)"""
        logits = torch.tensor([[10.0, 1.0, 2.0]], device=self.device)
        
        # Zero temperature should always pick argmax
        sample = Sampler.sample(logits, temperature=0.0)
        self.assertEqual(sample.item(), 0)  # Should pick first token (highest logit)

    def test_generation_request(self):
        """Test generation request creation"""
        request = GenerationRequest(
            request_id="test-123",
            prompt="Hello world",
            max_tokens=50,
            temperature=0.8,
            top_p=0.9,
            top_k=40
        )
        
        self.assertEqual(request.request_id, "test-123")
        self.assertEqual(request.prompt, "Hello world")
        self.assertEqual(request.max_tokens, 50)
        self.assertEqual(request.temperature, 0.8)

    def test_sequence_group_with_mock_tokenizer(self):
        """Test sequence group with mocked tokenizer"""
        # Mock tokenizer
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 15, 25, 35]  # 4 tokens
        tokenizer.eos_token_id = 2
        
        request = GenerationRequest(
            request_id="test",
            prompt="Hello world",
            max_tokens=10
        )
        
        seq_group = SequenceGroup(request, tokenizer)
        
        # Test initial state
        self.assertEqual(seq_group.prompt_len, 4)
        self.assertEqual(seq_group.get_len(), 4)
        self.assertEqual(seq_group.get_tokens(), [1, 15, 25, 35])
        self.assertFalse(seq_group.is_finished)
        
        # Test adding tokens
        seq_group.add_token(50)
        self.assertEqual(seq_group.get_len(), 5)
        self.assertFalse(seq_group.is_finished)
        
        # Test EOS token
        seq_group.add_token(2)  # EOS
        self.assertTrue(seq_group.is_finished)

    def test_scheduler_basic_operations(self):
        """Test scheduler basic operations"""
        # Mock KV cache
        kv_cache = Mock()
        kv_cache.allocate_blocks.return_value = [0, 1, 2]
        kv_cache.free_blocks = Mock()
        
        scheduler = BatchScheduler(kv_cache, max_batch_size=2)
        
        # Test initial state
        self.assertEqual(len(scheduler.waiting), 0)
        self.assertEqual(len(scheduler.running), 0)
        
        # Create mock sequence group
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2, 3]
        
        request = GenerationRequest(request_id="test1", prompt="Hi", max_tokens=5)
        seq_group = SequenceGroup(request, tokenizer)
        
        # Add request
        scheduler.add_request(seq_group)
        self.assertEqual(len(scheduler.waiting), 1)


class TestAPIComponents(unittest.TestCase):
    """Test API-related functionality"""

    def test_server_import(self):
        """Test that server module can be imported"""
        try:
            import server
            self.assertTrue(hasattr(server, 'app'))
        except ImportError as e:
            self.fail(f"Failed to import server module: {e}")

    def test_message_conversion(self):
        """Test chat message to prompt conversion"""
        from server import messages_to_prompt, ChatMessage
        
        messages = [
            ChatMessage(role="system", content="You are helpful"),
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there!"),
            ChatMessage(role="user", content="How are you?")
        ]
        
        prompt = messages_to_prompt(messages)
        
        # Should contain all parts
        self.assertIn("System:", prompt)
        self.assertIn("Human:", prompt)  
        self.assertIn("Assistant:", prompt)
        self.assertIn("You are helpful", prompt)
        self.assertIn("Hello", prompt)


def run_performance_check():
    """Check that tensors can be created and basic operations work"""
    print("🔧 Performance check...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   Using device: {device}")
    
    # Test basic tensor operations
    try:
        x = torch.randn(100, 100, device=device)
        y = torch.randn(100, 100, device=device)
        z = torch.matmul(x, y)
        
        print(f"   ✅ Tensor operations work (shape: {z.shape})")
        
        if device == 'cuda':
            print(f"   🎮 GPU memory: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        
        return True
    except Exception as e:
        print(f"   ❌ Tensor operations failed: {e}")
        return False


def main():
    """Run the simple test suite"""
    print("🧪 NANO vLLM SIMPLE TEST SUITE")
    print("=" * 40)
    
    # Performance check first
    perf_ok = run_performance_check()
    print()
    
    # Run unit tests
    print("🔍 Running unit tests...")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestBasicFunctionality))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIComponents))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 40)
    print("📊 SIMPLE TEST RESULTS")
    print("-" * 20)
    
    total = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = total - failed
    
    print(f"Tests run: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if result.failures:
        print("\n❌ Failures:")
        for test, error in result.failures:
            print(f"   {test}: {error}")
    
    if result.errors:
        print("\n💥 Errors:")
        for test, error in result.errors:
            print(f"   {test}: {error}")
    
    success = failed == 0 and perf_ok
    
    if success:
        print("\n🎉 All simple tests passed!")
        print("📝 Note: Full integration tests require model downloads")
    else:
        print("\n❌ Some tests failed!")
    
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)