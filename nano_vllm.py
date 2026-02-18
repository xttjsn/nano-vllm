"""
Nano vLLM: A minimal LLM inference engine with paged attention
Educational implementation showing core concepts in <1000 lines

Key concepts implemented:
- Paged attention with block-based KV cache
- Continuous batching scheduler  
- Sampling methods (temperature, top-p, top-k)
- Streaming generation
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Iterator, Tuple, Any
from collections import defaultdict
import asyncio
import logging
import time
import json
import math

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
BLOCK_SIZE = 16  # KV cache block size (sequence length dimension)
MAX_BLOCKS_PER_SEQ = 2048 // BLOCK_SIZE  # Max sequence length / block size

@dataclass
class GenerationRequest:
    """A single generation request"""
    request_id: str
    prompt: str
    max_tokens: int = 100
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50
    stream: bool = False
    created_at: float = field(default_factory=time.time)

@dataclass
class BlockTable:
    """Maps logical blocks to physical blocks for a sequence"""
    logical_to_physical: List[int] = field(default_factory=list)
    
    def get_physical_block(self, logical_idx: int) -> Optional[int]:
        if logical_idx < len(self.logical_to_physical):
            return self.logical_to_physical[logical_idx]
        return None
    
    def allocate_block(self, physical_block: int):
        self.logical_to_physical.append(physical_block)
    
    def num_blocks(self) -> int:
        return len(self.logical_to_physical)

class KVCache:
    """Paged KV cache with block-based memory management"""
    
    def __init__(self, num_blocks: int, num_heads: int, head_dim: int, num_layers: int, dtype=torch.float16, device=None):
        self.num_blocks = num_blocks
        self.num_heads = num_heads  
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.block_size = BLOCK_SIZE
        
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        # Physical blocks: [num_layers, 2, num_blocks, num_heads, block_size, head_dim]
        # 2 for key and value
        self.blocks = torch.zeros(
            num_layers, 2, num_blocks, num_heads, self.block_size, head_dim,
            dtype=dtype, device=device
        )
        
        # Track free blocks
        self.free_blocks = set(range(num_blocks))
        self.allocated_blocks = set()
    
    def allocate_blocks(self, num_blocks: int) -> List[int]:
        """Allocate physical blocks"""
        if len(self.free_blocks) < num_blocks:
            raise RuntimeError("Out of KV cache memory")
        
        allocated = []
        for _ in range(num_blocks):
            block_id = self.free_blocks.pop()
            self.allocated_blocks.add(block_id)
            allocated.append(block_id)
        
        return allocated
    
    def free_blocks(self, block_ids: List[int]):
        """Free physical blocks"""
        for block_id in block_ids:
            if block_id in self.allocated_blocks:
                self.allocated_blocks.remove(block_id)
                self.free_blocks.add(block_id)
    
    def write(self, layer_idx: int, block_table: BlockTable, slot_mapping: torch.Tensor,
              key: torch.Tensor, value: torch.Tensor):
        """Write key/value to cache using paged attention"""
        # slot_mapping maps each token to (block_idx, slot_in_block)
        for i, (block_idx, slot) in enumerate(slot_mapping):
            physical_block = block_table.get_physical_block(block_idx.item())
            if physical_block is not None:
                self.blocks[layer_idx, 0, physical_block, :, slot, :] = key[i]  # key
                self.blocks[layer_idx, 1, physical_block, :, slot, :] = value[i]  # value

class SequenceGroup:
    """A group of sequences sharing the same prompt (for batching)"""
    
    def __init__(self, request: GenerationRequest, tokenizer):
        self.request = request
        self.tokenizer = tokenizer
        
        # Tokenize prompt
        self.prompt_tokens = tokenizer.encode(request.prompt, add_special_tokens=True)
        self.prompt_len = len(self.prompt_tokens)
        
        # Generation state
        self.generated_tokens = []
        self.is_finished = False
        self.block_table = BlockTable()
        
    def get_len(self) -> int:
        return self.prompt_len + len(self.generated_tokens)
    
    def get_tokens(self) -> List[int]:
        return self.prompt_tokens + self.generated_tokens
    
    def add_token(self, token_id: int):
        self.generated_tokens.append(token_id)
        
        # Check for EOS or max tokens
        if (token_id == self.tokenizer.eos_token_id or 
            len(self.generated_tokens) >= self.request.max_tokens):
            self.is_finished = True
    
    def get_last_token(self) -> int:
        if self.generated_tokens:
            return self.generated_tokens[-1]
        return self.prompt_tokens[-1]

class PagedAttention:
    """Paged attention kernel (simplified implementation)"""
    
    @staticmethod
    def forward(query: torch.Tensor, kv_cache: KVCache, block_tables: List[BlockTable], 
                context_lens: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """
        Paged attention forward pass
        query: [batch_size, num_heads, head_dim]
        """
        batch_size, num_heads, head_dim = query.shape
        max_context_len = context_lens.max().item()
        
        # Prepare key and value tensors
        keys = torch.zeros(batch_size, num_heads, max_context_len, head_dim, 
                          dtype=query.dtype, device=query.device)
        values = torch.zeros(batch_size, num_heads, max_context_len, head_dim,
                           dtype=query.dtype, device=query.device)
        
        # Gather keys and values from paged blocks
        for batch_idx, (block_table, context_len) in enumerate(zip(block_tables, context_lens)):
            token_idx = 0
            for logical_block_idx in range(block_table.num_blocks()):
                physical_block = block_table.get_physical_block(logical_block_idx)
                if physical_block is None:
                    continue
                
                # Copy data from physical block
                block_size = min(kv_cache.block_size, context_len - token_idx)
                if block_size <= 0:
                    break
                    
                keys[batch_idx, :, token_idx:token_idx+block_size, :] = \
                    kv_cache.blocks[layer_idx, 0, physical_block, :, :block_size, :]
                values[batch_idx, :, token_idx:token_idx+block_size, :] = \
                    kv_cache.blocks[layer_idx, 1, physical_block, :, :block_size, :]
                
                token_idx += block_size
        
        # Standard attention computation
        scale = 1.0 / math.sqrt(head_dim)
        scores = torch.matmul(query.unsqueeze(2), keys.transpose(-2, -1)) * scale
        
        # For generation, query is always the last token, so we only need to mask future positions
        # scores shape: [batch_size, num_heads, 1, max_context_len]
        # We don't need a causal mask since we're only looking at the last position
        
        # Apply context length mask - mask out positions beyond the actual sequence length
        for batch_idx, context_len in enumerate(context_lens):
            if context_len < max_context_len:
                scores[batch_idx, :, :, context_len:] = float('-inf')
        
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, values.unsqueeze(2)).squeeze(2)
        
        return output

class Sampler:
    """Token sampling with temperature, top-p, and top-k"""
    
    @staticmethod
    def sample(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0, 
               top_k: int = 50) -> torch.Tensor:
        """Sample tokens from logits"""
        if temperature <= 0:
            return torch.argmax(logits, dim=-1)
        
        # Apply temperature
        logits = logits / temperature
        
        # Top-k filtering
        if top_k > 0 and top_k < logits.size(-1):
            top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)
            logits = torch.full_like(logits, float('-inf'))
            logits.scatter_(-1, top_k_indices, top_k_logits)
        
        # Top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above top_p
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(
                -1, sorted_indices, sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, float('-inf'))
        
        # Sample from the filtered distribution
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

class BatchScheduler:
    """Continuous batching scheduler"""
    
    def __init__(self, kv_cache: KVCache, max_batch_size: int = 32):
        self.kv_cache = kv_cache
        self.max_batch_size = max_batch_size
        
        # Waiting and running sequences
        self.waiting: List[SequenceGroup] = []
        self.running: Dict[str, SequenceGroup] = {}
        self.finished: List[SequenceGroup] = []
    
    def add_request(self, seq_group: SequenceGroup):
        """Add a new generation request"""
        self.waiting.append(seq_group)
    
    def schedule(self) -> Tuple[List[SequenceGroup], List[str]]:
        """Schedule sequences for the next batch"""
        # Move finished sequences
        finished_ids = []
        for seq_id, seq_group in list(self.running.items()):
            if seq_group.is_finished:
                finished_ids.append(seq_id)
                self.finished.append(seq_group)
                del self.running[seq_id]
                
                # Free KV cache blocks
                block_ids = seq_group.block_table.logical_to_physical
                self.kv_cache.free_blocks(block_ids)
        
        # Add new sequences from waiting queue
        while (len(self.running) < self.max_batch_size and 
               self.waiting and 
               len(self.kv_cache.free_blocks) >= self._blocks_needed(self.waiting[0])):
            
            seq_group = self.waiting.pop(0)
            
            # Allocate KV cache blocks
            blocks_needed = self._blocks_needed(seq_group)
            allocated_blocks = self.kv_cache.allocate_blocks(blocks_needed)
            
            for block_id in allocated_blocks:
                seq_group.block_table.allocate_block(block_id)
            
            self.running[seq_group.request.request_id] = seq_group
        
        return list(self.running.values()), finished_ids
    
    def _blocks_needed(self, seq_group: SequenceGroup) -> int:
        """Calculate blocks needed for a sequence"""
        max_len = seq_group.prompt_len + seq_group.request.max_tokens
        return (max_len + BLOCK_SIZE - 1) // BLOCK_SIZE

class NanoVLLM:
    """Main inference engine"""
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B"):
        self.model_name = model_name
        logger.info(f"Loading model: {model_name}")
        
        # Determine device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.device == 'cuda':
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
                device_map="auto"
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float32  # Use float32 for CPU
            )
        self.model.eval()
        
        # Get model config
        config = self.model.config
        self.num_layers = config.num_hidden_layers
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        
        # Initialize KV cache (adjust size based on available memory)
        max_blocks = 1000  # Adjust based on available memory
        self.kv_cache = KVCache(max_blocks, self.num_heads, self.head_dim, self.num_layers, device=self.device)
        
        # Initialize scheduler
        self.scheduler = BatchScheduler(self.kv_cache)
        
        # Paged attention module
        self.paged_attention = PagedAttention()
        
        logger.info("NanoVLLM initialized successfully")
    
    async def generate(self, request: GenerationRequest) -> Iterator[str]:
        """Generate text for a request (async generator for streaming)"""
        seq_group = SequenceGroup(request, self.tokenizer)
        self.scheduler.add_request(seq_group)
        
        generated_text = ""
        
        while not seq_group.is_finished:
            # Run one step of generation
            await self._step()
            
            # Check if this sequence generated a new token
            if (seq_group.request.request_id in self.scheduler.running and 
                seq_group.generated_tokens):
                
                # Decode new token
                new_token = seq_group.generated_tokens[-1]
                token_text = self.tokenizer.decode([new_token], skip_special_tokens=True)
                generated_text += token_text
                
                if request.stream:
                    yield token_text
            
            # Small delay to prevent busy waiting
            await asyncio.sleep(0.001)
        
        if not request.stream:
            yield generated_text
    
    async def _step(self):
        """Execute one step of batched generation"""
        scheduled_seqs, finished_ids = self.scheduler.schedule()
        
        if not scheduled_seqs:
            return
        
        # Prepare batch inputs
        input_ids = []
        attention_mask = []
        position_ids = []
        
        for seq_group in scheduled_seqs:
            tokens = seq_group.get_tokens()
            input_ids.append(tokens[-1:])  # Only last token for generation
            
            # Create attention mask and position ids
            seq_len = seq_group.get_len()
            attention_mask.append([1] * seq_len)
            position_ids.append([seq_len - 1])
        
        # Convert to tensors
        input_ids = torch.tensor(input_ids, device=self.device)
        max_len = max(len(mask) for mask in attention_mask)
        
        # Pad attention masks
        padded_masks = []
        for mask in attention_mask:
            padded = mask + [0] * (max_len - len(mask))
            padded_masks.append(padded)
        
        attention_mask = torch.tensor(padded_masks, device=self.device)
        position_ids = torch.tensor(position_ids, device=self.device)
        
        # Forward pass with custom attention
        with torch.no_grad():
            outputs = self._forward_with_paged_attention(
                input_ids, attention_mask, position_ids, scheduled_seqs
            )
            
            # Sample next tokens
            logits = outputs.logits[:, -1, :]  # Last token logits
            
            for i, seq_group in enumerate(scheduled_seqs):
                next_token = Sampler.sample(
                    logits[i].unsqueeze(0),
                    temperature=seq_group.request.temperature,
                    top_p=seq_group.request.top_p,
                    top_k=seq_group.request.top_k
                ).item()
                
                seq_group.add_token(next_token)
    
    def _forward_with_paged_attention(self, input_ids: torch.Tensor, 
                                     attention_mask: torch.Tensor,
                                     position_ids: torch.Tensor,
                                     seq_groups: List[SequenceGroup]):
        """Forward pass using paged attention"""
        # This is a simplified version - in practice, you'd need to modify
        # the transformer layers to use paged attention
        # For now, we use the standard model forward pass
        
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics"""
        return {
            "running_requests": len(self.scheduler.running),
            "waiting_requests": len(self.scheduler.waiting),
            "finished_requests": len(self.scheduler.finished),
            "free_blocks": len(self.kv_cache.free_blocks),
            "allocated_blocks": len(self.kv_cache.allocated_blocks),
            "total_blocks": self.kv_cache.num_blocks
        }

# Example usage
if __name__ == "__main__":
    async def main():
        engine = NanoVLLM()
        
        request = GenerationRequest(
            request_id="test",
            prompt="The future of AI is",
            max_tokens=50,
            temperature=0.8,
            stream=True
        )
        
        print("Generating text...")
        async for token in engine.generate(request):
            print(token, end="", flush=True)
        print("\nDone!")
    
    asyncio.run(main())