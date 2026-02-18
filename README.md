# Nano vLLM

A complete, working LLM inference engine with paged attention in under 1,000 lines of Python. This is an educational implementation that demonstrates the core concepts behind modern LLM serving systems like vLLM.

## 🎯 What This Is

A minimal but functional implementation of:
- **Paged Attention**: Block-based KV cache management for memory efficiency
- **Continuous Batching**: Handle multiple concurrent requests efficiently  
- **OpenAI-Compatible API**: Standard `/v1/completions` and `/v1/chat/completions` endpoints
- **Streaming Support**: Server-sent events (SSE) for real-time generation
- **Advanced Sampling**: Temperature, top-p, top-k sampling methods

## 🏗️ Architecture

### Core Components

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   FastAPI       │    │   NanoVLLM       │    │   KV Cache      │
│   Server        │────│   Engine         │────│   (Paged)       │
│                 │    │                  │    │                 │
│ • OpenAI API    │    │ • Model Loading  │    │ • Block Mgmt    │
│ • Streaming     │    │ • Scheduling     │    │ • Memory Pool   │
│ • Request Mgmt  │    │ • Generation     │    │ • Paged Attn    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Paged Attention Explained

Traditional attention stores KV cache as continuous tensors:
```python
# Memory inefficient - must allocate max_length upfront
cache = torch.zeros(batch, heads, max_seq_len, head_dim)
```

Paged attention uses **fixed-size blocks** (like OS virtual memory):
```python
# Memory efficient - allocate blocks as needed
blocks = torch.zeros(num_blocks, heads, block_size, head_dim)
block_table = [0, 2, 7, 15]  # Maps logical → physical blocks
```

**Benefits:**
- No memory fragmentation
- Dynamic allocation 
- Better batching (sequences don't need same length)
- Memory sharing for common prefixes

### Continuous Batching

Instead of waiting for all sequences to finish:
```
Traditional: [Req1----] [Req2----] [Req3----]  ← Sequential
Continuous:  [Req1----]
             [Req2--------]
                [Req3--]                       ← Overlapped
```

New requests join the batch as slots become available.

## 📁 File Structure

```
nano-vllm/
├── nano_vllm.py    # Core engine (454 lines)
│   ├── KVCache           - Paged memory management  
│   ├── PagedAttention    - Attention computation
│   ├── BatchScheduler    - Continuous batching
│   ├── Sampler          - Token sampling methods
│   └── NanoVLLM         - Main orchestrator
│
├── server.py       # FastAPI server (363 lines)  
│   ├── OpenAI API endpoints
│   ├── Streaming support (SSE)
│   └── Request/response models
│
├── requirements.txt
└── README.md
```

**Total: ~850 lines** (under 1,000 line goal!)

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Server

```bash
# Start the server (will download Qwen2.5-0.5B model on first run)
python server.py
```

Server runs on `http://localhost:8000`

### 3. Test It Out

#### Text Completion
```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The future of AI is",
    "max_tokens": 50,
    "temperature": 0.8
  }'
```

#### Chat Completion
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain quantum computing in simple terms"}
    ],
    "max_tokens": 100,
    "temperature": 0.7
  }'
```

#### Streaming
```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a short story about",
    "max_tokens": 200,
    "stream": true
  }'
```

## 🧠 How Paged Attention Works

### 1. Block Allocation
```python
# Each sequence gets a block table mapping logical → physical blocks
seq_blocks = [0, 3, 7]  # Physical blocks allocated to this sequence

# Block 0: tokens 0-15
# Block 3: tokens 16-31  
# Block 7: tokens 32-47
```

### 2. KV Storage
```python
# Instead of: cache[batch_idx, layer, head, seq_pos, dim]
# We use: blocks[layer, key/value, physical_block, head, block_pos, dim]

kv_cache.blocks[layer_idx, 0, physical_block, :, slot, :] = key_states
kv_cache.blocks[layer_idx, 1, physical_block, :, slot, :] = value_states
```

### 3. Attention Computation
```python
# Gather keys/values from physical blocks based on block table
for logical_block in range(seq_block_table.num_blocks()):
    physical_block = seq_block_table.get_physical_block(logical_block)
    keys[batch_idx, :, token_range] = kv_cache.blocks[layer, 0, physical_block]
    values[batch_idx, :, token_range] = kv_cache.blocks[layer, 1, physical_block]
```

## ⚙️ Configuration

### Model Selection
Edit `nano_vllm.py` to change the model:
```python
engine = NanoVLLM("microsoft/DialoGPT-small")  # Smaller model
engine = NanoVLLM("Qwen/Qwen2.5-1.5B")        # Larger model
```

### Memory Settings
Adjust block allocation based on your GPU:
```python
# In NanoVLLM.__init__()
max_blocks = 2000  # More blocks = more concurrent sequences
BLOCK_SIZE = 32    # Larger blocks = less overhead, more memory waste
```

### Batch Size
```python
# In BatchScheduler.__init__()
max_batch_size = 64  # More concurrent requests
```

## 📊 Performance Tips

1. **GPU Memory**: Adjust `max_blocks` based on available VRAM
2. **Block Size**: Powers of 2 (16, 32, 64) work best
3. **Batch Size**: Balance latency vs throughput
4. **Model Size**: Start small (0.5B) for development

## 🔍 Monitoring

Check server stats:
```bash
curl http://localhost:8000/stats
```

Returns:
```json
{
  "running_requests": 3,
  "waiting_requests": 1,
  "free_blocks": 847,
  "allocated_blocks": 153,
  "total_blocks": 1000
}
```

## 🎓 Educational Value

Each component teaches key concepts:

- **KVCache**: Memory management and block allocation
- **PagedAttention**: How attention scales with paging
- **BatchScheduler**: Request lifecycle and resource allocation  
- **Sampler**: Token generation and probability distributions
- **Server**: API design and streaming protocols

## 🔧 Extending

Want to add features? Here are some ideas:

### Beam Search
```python
class BeamSearchSampler:
    def sample(self, logits, num_beams=4):
        # Keep top-k sequences at each step
        pass
```

### Speculative Decoding
```python
class SpeculativeDecoder:
    def __init__(self, draft_model, target_model):
        # Use small model to predict, verify with large model
        pass
```

### Quantization Support
```python
# Add 8-bit/4-bit quantization
from transformers import BitsAndBytesConfig

config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=config)
```

## 🐛 Known Limitations

This is an educational implementation. Production systems need:

- **Better Error Handling**: Graceful failures and recovery
- **Advanced Scheduling**: Priority queues, preemption
- **Model Parallelism**: Multi-GPU support  
- **Quantization**: 8-bit/4-bit inference
- **More Optimizations**: Flash Attention, custom CUDA kernels

## 📚 Further Reading

- [vLLM Paper](https://arxiv.org/abs/2309.06180): Original paged attention research
- [PagedAttention Blog](https://blog.vllm.ai/2023/06/20/vllm.html): Detailed explanation
- [Continuous Batching](https://www.anyscale.com/blog/continuous-batching-llm-inference): Why it matters
- [Flash Attention](https://arxiv.org/abs/2205.14135): Memory-efficient attention

## 🤝 Contributing

This is a learning project! Feel free to:
- Add comments explaining complex parts
- Implement missing features
- Optimize performance
- Fix bugs

The goal is educational clarity over production performance.

## 📄 License

MIT License - Feel free to use this code for learning and teaching!

---

**Total Lines**: ~850 lines of clean, educational Python code that actually works! 🎉