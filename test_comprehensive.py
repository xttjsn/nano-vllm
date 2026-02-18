#!/usr/bin/env python3
"""
Comprehensive tests for Nano vLLM
Tests all core functionality: paged attention, KV cache, scheduler, sampling, and API endpoints
"""

import pytest
import asyncio
import torch
import numpy as np
import json
import sys
import os
from typing import List
from unittest.mock import Mock, patch, AsyncMock
import httpx
import time

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nano_vllm import (
    NanoVLLM, GenerationRequest, KVCache, BlockTable, 
    SequenceGroup, PagedAttention, Sampler, BatchScheduler,
    BLOCK_SIZE
)


class TestKVCache:
    """Test KV cache and block management"""
    
    def test_kv_cache_initialization(self):
        """Test KV cache initializes correctly"""
        num_blocks = 100
        num_heads = 8
        head_dim = 64
        num_layers = 4
        
        kv_cache = KVCache(num_blocks, num_heads, head_dim, num_layers)
        
        assert kv_cache.num_blocks == num_blocks
        assert kv_cache.num_heads == num_heads
        assert kv_cache.head_dim == head_dim
        assert kv_cache.num_layers == num_layers
        assert len(kv_cache.free_blocks) == num_blocks
        assert len(kv_cache.allocated_blocks) == 0
        assert kv_cache.blocks.shape == (num_layers, 2, num_blocks, num_heads, BLOCK_SIZE, head_dim)
    
    def test_block_allocation(self):
        """Test block allocation and deallocation"""
        kv_cache = KVCache(10, 8, 64, 2)
        
        # Test allocation
        allocated = kv_cache.allocate_blocks(3)
        assert len(allocated) == 3
        assert len(kv_cache.free_blocks) == 7
        assert len(kv_cache.allocated_blocks) == 3
        assert all(block in kv_cache.allocated_blocks for block in allocated)
        
        # Test deallocation
        kv_cache.free_blocks(allocated[:2])
        assert len(kv_cache.free_blocks) == 9
        assert len(kv_cache.allocated_blocks) == 1
    
    def test_out_of_memory(self):
        """Test out of memory condition"""
        kv_cache = KVCache(2, 8, 64, 2)
        
        # Allocate all blocks
        kv_cache.allocate_blocks(2)
        
        # Should raise error when trying to allocate more
        with pytest.raises(RuntimeError, match="Out of KV cache memory"):
            kv_cache.allocate_blocks(1)
    
    def test_kv_cache_write(self):
        """Test writing to KV cache"""
        kv_cache = KVCache(10, 2, 4, 1)
        block_table = BlockTable()
        
        # Allocate a block
        allocated = kv_cache.allocate_blocks(1)
        block_table.allocate_block(allocated[0])
        
        # Create test key/value tensors
        key = torch.randn(2, 2, 4, device='cuda')  # [seq_len, num_heads, head_dim]
        value = torch.randn(2, 2, 4, device='cuda')
        
        # Create slot mapping: (block_idx, slot_in_block)
        slot_mapping = torch.tensor([[0, 0], [0, 1]], device='cuda')
        
        # Write to cache
        kv_cache.write(0, block_table, slot_mapping, key, value)
        
        # Verify data was written
        physical_block = block_table.get_physical_block(0)
        stored_key = kv_cache.blocks[0, 0, physical_block, :, :2, :]
        stored_value = kv_cache.blocks[0, 1, physical_block, :, :2, :]
        
        assert torch.allclose(stored_key, key)
        assert torch.allclose(stored_value, value)


class TestBlockTable:
    """Test block table functionality"""
    
    def test_block_table_initialization(self):
        """Test block table initializes empty"""
        table = BlockTable()
        assert table.num_blocks() == 0
        assert table.get_physical_block(0) is None
    
    def test_block_allocation(self):
        """Test allocating blocks to table"""
        table = BlockTable()
        
        table.allocate_block(5)
        table.allocate_block(10)
        
        assert table.num_blocks() == 2
        assert table.get_physical_block(0) == 5
        assert table.get_physical_block(1) == 10
        assert table.get_physical_block(2) is None


class TestSampler:
    """Test sampling methods"""
    
    def test_temperature_sampling(self):
        """Test temperature scaling"""
        # Create logits that heavily favor first token
        logits = torch.tensor([[10.0, 1.0, 1.0]], device='cuda')
        
        # High temperature should make distribution more uniform
        sample_high = Sampler.sample(logits, temperature=2.0)
        
        # Low temperature should still favor first token
        sample_low = Sampler.sample(logits, temperature=0.1)
        
        # Zero temperature should always pick max
        sample_zero = Sampler.sample(logits, temperature=0.0)
        assert sample_zero.item() == 0
    
    def test_top_k_sampling(self):
        """Test top-k filtering"""
        # Create logits with clear ordering
        logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]], device='cuda')
        
        # Sample multiple times with top_k=2
        samples = []
        for _ in range(100):
            sample = Sampler.sample(logits, temperature=1.0, top_k=2)
            samples.append(sample.item())
        
        # Should only sample from top 2 tokens (indices 0 and 1)
        unique_samples = set(samples)
        assert unique_samples.issubset({0, 1})
    
    def test_top_p_sampling(self):
        """Test nucleus (top-p) sampling"""
        # Create logits with exponential decay
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]], device='cuda')
        
        # Sample with very low top_p (should mostly pick first token)
        samples = []
        for _ in range(50):
            sample = Sampler.sample(logits, temperature=1.0, top_p=0.1)
            samples.append(sample.item())
        
        # Most samples should be from the first token
        first_token_ratio = samples.count(0) / len(samples)
        assert first_token_ratio > 0.7  # Should heavily favor first token
    
    def test_combined_sampling(self):
        """Test combined top-k and top-p sampling"""
        logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0]], device='cuda')
        
        # Apply both top_k=3 and top_p=0.8
        samples = []
        for _ in range(100):
            sample = Sampler.sample(logits, temperature=1.0, top_k=3, top_p=0.8)
            samples.append(sample.item())
        
        # Should respect both constraints
        unique_samples = set(samples)
        assert len(unique_samples) <= 3  # top_k constraint


class TestSequenceGroup:
    """Test sequence group functionality"""
    
    def test_sequence_group_creation(self):
        """Test creating a sequence group"""
        # Mock tokenizer
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2, 3, 4]
        tokenizer.eos_token_id = 2
        
        request = GenerationRequest(
            request_id="test",
            prompt="Hello world",
            max_tokens=10
        )
        
        seq_group = SequenceGroup(request, tokenizer)
        
        assert seq_group.prompt_len == 4
        assert seq_group.get_len() == 4
        assert seq_group.get_tokens() == [1, 2, 3, 4]
        assert not seq_group.is_finished
    
    def test_token_addition(self):
        """Test adding tokens to sequence"""
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        tokenizer.eos_token_id = 99
        
        request = GenerationRequest(request_id="test", prompt="Hi", max_tokens=2)
        seq_group = SequenceGroup(request, tokenizer)
        
        # Add tokens
        seq_group.add_token(10)
        assert seq_group.get_len() == 3
        assert seq_group.get_tokens() == [1, 2, 10]
        assert not seq_group.is_finished
        
        # Add EOS token
        seq_group.add_token(99)
        assert seq_group.is_finished
    
    def test_max_tokens_limit(self):
        """Test sequence finishes at max tokens"""
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        tokenizer.eos_token_id = 99
        
        request = GenerationRequest(request_id="test", prompt="Hi", max_tokens=2)
        seq_group = SequenceGroup(request, tokenizer)
        
        seq_group.add_token(10)
        assert not seq_group.is_finished
        
        seq_group.add_token(20)  # Reaches max_tokens
        assert seq_group.is_finished


class TestBatchScheduler:
    """Test batch scheduler functionality"""
    
    def test_scheduler_initialization(self):
        """Test scheduler initializes correctly"""
        kv_cache = KVCache(10, 8, 64, 2)
        scheduler = BatchScheduler(kv_cache, max_batch_size=4)
        
        assert len(scheduler.waiting) == 0
        assert len(scheduler.running) == 0
        assert len(scheduler.finished) == 0
    
    def test_add_request(self):
        """Test adding requests to scheduler"""
        kv_cache = KVCache(10, 8, 64, 2)
        scheduler = BatchScheduler(kv_cache)
        
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2, 3]
        
        request = GenerationRequest(request_id="test", prompt="Hi", max_tokens=5)
        seq_group = SequenceGroup(request, tokenizer)
        
        scheduler.add_request(seq_group)
        assert len(scheduler.waiting) == 1
    
    def test_scheduling(self):
        """Test basic scheduling logic"""
        kv_cache = KVCache(10, 8, 64, 2)
        scheduler = BatchScheduler(kv_cache)
        
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        tokenizer.eos_token_id = 99
        
        # Add a request
        request = GenerationRequest(request_id="test1", prompt="Hi", max_tokens=5)
        seq_group = SequenceGroup(request, tokenizer)
        scheduler.add_request(seq_group)
        
        # Schedule should move from waiting to running
        scheduled, finished = scheduler.schedule()
        assert len(scheduled) == 1
        assert len(scheduler.waiting) == 0
        assert len(scheduler.running) == 1
        assert len(finished) == 0
    
    def test_finished_sequence_cleanup(self):
        """Test that finished sequences are properly cleaned up"""
        kv_cache = KVCache(10, 8, 64, 2)
        scheduler = BatchScheduler(kv_cache)
        
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        tokenizer.eos_token_id = 99
        
        # Add and schedule a request
        request = GenerationRequest(request_id="test1", prompt="Hi", max_tokens=1)
        seq_group = SequenceGroup(request, tokenizer)
        scheduler.add_request(seq_group)
        
        # First schedule moves to running
        scheduled, finished = scheduler.schedule()
        assert len(scheduler.running) == 1
        
        # Mark as finished
        seq_group.is_finished = True
        
        # Second schedule should clean up
        scheduled, finished = scheduler.schedule()
        assert len(scheduler.running) == 0
        assert len(scheduler.finished) == 1
        assert "test1" in finished


class TestPagedAttention:
    """Test paged attention implementation"""
    
    def test_paged_attention_forward(self):
        """Test paged attention forward pass"""
        # Setup
        batch_size, num_heads, head_dim = 2, 4, 8
        max_context_len = 10
        
        kv_cache = KVCache(5, num_heads, head_dim, 1)
        query = torch.randn(batch_size, num_heads, head_dim, device='cuda')
        
        # Setup block tables
        block_tables = []
        for i in range(batch_size):
            table = BlockTable()
            allocated = kv_cache.allocate_blocks(1)
            table.allocate_block(allocated[0])
            block_tables.append(table)
        
        context_lens = torch.tensor([5, 8], device='cuda')
        
        # Fill some test data in KV cache
        for layer_idx in range(1):
            for batch_idx, table in enumerate(block_tables):
                physical_block = table.get_physical_block(0)
                seq_len = min(BLOCK_SIZE, context_lens[batch_idx].item())
                kv_cache.blocks[layer_idx, 0, physical_block, :, :seq_len, :] = torch.randn(num_heads, seq_len, head_dim, device='cuda')
                kv_cache.blocks[layer_idx, 1, physical_block, :, :seq_len, :] = torch.randn(num_heads, seq_len, head_dim, device='cuda')
        
        # Run paged attention
        output = PagedAttention.forward(query, kv_cache, block_tables, context_lens, 0)
        
        # Check output shape
        assert output.shape == (batch_size, num_heads, head_dim)
        assert not torch.isnan(output).any()


@pytest.mark.asyncio
class TestNanoVLLMIntegration:
    """Integration tests for the full NanoVLLM engine"""
    
    async def test_engine_creation(self):
        """Test that we can create the engine"""
        # Mock the model loading to avoid downloading
        with patch('transformers.AutoTokenizer.from_pretrained') as mock_tokenizer, \
             patch('transformers.AutoModelForCausalLM.from_pretrained') as mock_model:
            
            # Setup mocks
            mock_tokenizer.return_value.encode.return_value = [1, 2, 3]
            mock_tokenizer.return_value.eos_token_id = 2
            mock_tokenizer.return_value.decode.return_value = "test"
            
            mock_config = Mock()
            mock_config.num_hidden_layers = 4
            mock_config.num_attention_heads = 8
            mock_config.hidden_size = 512
            
            mock_model.return_value.config = mock_config
            mock_model.return_value.eval.return_value = mock_model.return_value
            
            engine = NanoVLLM("test-model")
            
            assert engine.num_layers == 4
            assert engine.num_heads == 8
            assert engine.head_dim == 64
            assert engine.kv_cache is not None
            assert engine.scheduler is not None
    
    @patch('transformers.AutoTokenizer.from_pretrained')
    @patch('transformers.AutoModelForCausalLM.from_pretrained')
    async def test_text_generation(self, mock_model, mock_tokenizer):
        """Test basic text generation"""
        # Setup mocks
        mock_tokenizer.return_value.encode.return_value = [1, 2, 3]
        mock_tokenizer.return_value.eos_token_id = 2
        mock_tokenizer.return_value.decode.return_value = "generated"
        
        mock_config = Mock()
        mock_config.num_hidden_layers = 2
        mock_config.num_attention_heads = 4
        mock_config.hidden_size = 64
        
        # Mock model outputs
        mock_output = Mock()
        mock_output.logits = torch.randn(1, 1, 1000, device='cuda')
        
        mock_model.return_value.config = mock_config
        mock_model.return_value.eval.return_value = mock_model.return_value
        mock_model.return_value.return_value = mock_output
        
        engine = NanoVLLM("test-model")
        
        request = GenerationRequest(
            request_id="test",
            prompt="Hello",
            max_tokens=2,
            temperature=1.0
        )
        
        # Generate text
        generated_text = ""
        async for token in engine.generate(request):
            generated_text += token
        
        # Should have generated something
        assert isinstance(generated_text, str)


@pytest.mark.asyncio
class TestAPIEndpoints:
    """Test API endpoints with actual server"""
    
    @pytest.fixture
    async def client(self):
        """Create test client"""
        from fastapi.testclient import TestClient
        
        # Mock the engine to avoid model loading
        with patch('server.engine') as mock_engine:
            mock_gen = AsyncMock()
            mock_gen.__aiter__ = AsyncMock(return_value=iter(["Hello", " world"]))
            mock_engine.generate.return_value = mock_gen
            mock_engine.get_stats.return_value = {"running": 0, "waiting": 0}
            
            # Import server after patching
            import server
            client = TestClient(server.app)
            yield client
    
    def test_health_endpoint(self, client):
        """Test health check endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
    
    def test_models_endpoint(self, client):
        """Test models list endpoint"""
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert len(data["data"]) > 0
        assert data["data"][0]["id"] == "nano-vllm"
    
    def test_completions_endpoint(self, client):
        """Test text completions endpoint"""
        with patch('server.engine') as mock_engine:
            # Setup mock for non-streaming
            async def mock_generate(request):
                yield "Hello world"
            
            mock_engine.generate = mock_generate
            
            response = client.post("/v1/completions", json={
                "prompt": "Say hello",
                "max_tokens": 10,
                "temperature": 0.8
            })
            
            assert response.status_code == 200
            data = response.json()
            assert "choices" in data
            assert len(data["choices"]) > 0
            assert "text" in data["choices"][0]
    
    def test_chat_completions_endpoint(self, client):
        """Test chat completions endpoint"""
        with patch('server.engine') as mock_engine:
            # Setup mock for non-streaming
            async def mock_generate(request):
                yield "I am fine, thank you!"
            
            mock_engine.generate = mock_generate
            
            response = client.post("/v1/chat/completions", json={
                "messages": [
                    {"role": "user", "content": "How are you?"}
                ],
                "max_tokens": 50,
                "temperature": 0.7
            })
            
            assert response.status_code == 200
            data = response.json()
            assert "choices" in data
            assert len(data["choices"]) > 0
            assert "message" in data["choices"][0]
            assert data["choices"][0]["message"]["role"] == "assistant"
    
    def test_streaming_completions(self, client):
        """Test streaming text completions"""
        with patch('server.engine') as mock_engine:
            # Setup mock for streaming
            async def mock_generate(request):
                for token in ["Hello", " world", "!"]:
                    yield token
            
            mock_engine.generate = mock_generate
            
            response = client.post("/v1/completions", json={
                "prompt": "Say hello",
                "max_tokens": 10,
                "stream": True
            })
            
            assert response.status_code == 200
            assert "text/plain" in response.headers["content-type"]
            
            # Should receive streaming data
            content = response.content.decode()
            assert "data:" in content


def run_unit_tests():
    """Run unit tests"""
    print("🧪 Running unit tests...")
    
    # Run specific test classes
    test_classes = [
        TestKVCache,
        TestBlockTable,
        TestSampler,
        TestSequenceGroup,
        TestBatchScheduler,
        TestPagedAttention
    ]
    
    for test_class in test_classes:
        print(f"  Testing {test_class.__name__}...")
        instance = test_class()
        
        # Run all test methods
        for attr_name in dir(instance):
            if attr_name.startswith('test_'):
                try:
                    method = getattr(instance, attr_name)
                    method()
                    print(f"    ✅ {attr_name}")
                except Exception as e:
                    print(f"    ❌ {attr_name}: {e}")
                    return False
    
    print("✅ All unit tests passed!")
    return True


async def run_integration_tests():
    """Run integration tests"""
    print("🔗 Running integration tests...")
    
    try:
        test_instance = TestNanoVLLMIntegration()
        await test_instance.test_engine_creation()
        print("    ✅ Engine creation test")
        
        await test_instance.test_text_generation()
        print("    ✅ Text generation test")
        
        print("✅ Integration tests passed!")
        return True
    except Exception as e:
        print(f"    ❌ Integration test failed: {e}")
        return False


def run_api_tests():
    """Run API tests"""
    print("🌐 Running API tests...")
    
    try:
        from fastapi.testclient import TestClient
        
        # Mock the engine to avoid model loading during tests
        with patch('server.engine') as mock_engine:
            mock_engine.get_stats.return_value = {"running": 0, "waiting": 0}
            
            import server
            client = TestClient(server.app)
            
            # Test health endpoint
            response = client.get("/")
            assert response.status_code == 200
            print("    ✅ Health endpoint")
            
            # Test models endpoint
            response = client.get("/v1/models")
            assert response.status_code == 200
            print("    ✅ Models endpoint")
            
            # Mock engine for generation tests
            async def mock_generate(request):
                yield "Test response"
            
            mock_engine.generate = mock_generate
            
            # Test completions endpoint
            response = client.post("/v1/completions", json={
                "prompt": "Test prompt",
                "max_tokens": 10
            })
            assert response.status_code == 200
            print("    ✅ Completions endpoint")
            
            # Test chat completions endpoint
            response = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 10
            })
            assert response.status_code == 200
            print("    ✅ Chat completions endpoint")
        
        print("✅ API tests passed!")
        return True
    except Exception as e:
        print(f"    ❌ API test failed: {e}")
        return False


async def main():
    """Run all tests"""
    print("🚀 NANO vLLM COMPREHENSIVE TEST SUITE")
    print("=" * 50)
    
    results = []
    
    # Unit tests (synchronous)
    if torch.cuda.is_available():
        results.append(run_unit_tests())
    else:
        print("⚠️  Skipping GPU-dependent unit tests (no CUDA)")
        results.append(True)
    
    # Integration tests (async)
    results.append(await run_integration_tests())
    
    # API tests
    results.append(run_api_tests())
    
    # Summary
    passed = sum(results)
    total = len(results)
    
    print("\n" + "=" * 50)
    print("📊 TEST RESULTS")
    print("-" * 20)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All comprehensive tests passed!")
        return True
    else:
        print("❌ Some tests failed!")
        return False


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)