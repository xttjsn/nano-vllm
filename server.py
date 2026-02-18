"""
Nano vLLM Server: OpenAI-compatible API server
Provides /v1/completions and /v1/chat/completions endpoints with streaming support
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union, AsyncGenerator
import asyncio
import json
import time
import uuid
import logging
from contextlib import asynccontextmanager

from nano_vllm import NanoVLLM, GenerationRequest

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global engine instance
engine: Optional[NanoVLLM] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global engine
    logger.info("Starting Nano vLLM server...")
    engine = NanoVLLM()
    logger.info("Nano vLLM server ready!")
    yield
    # Shutdown
    logger.info("Shutting down Nano vLLM server...")

app = FastAPI(
    title="Nano vLLM",
    description="Minimal LLM inference engine with paged attention",
    version="0.1.0",
    lifespan=lifespan
)

# OpenAI API Models

class CompletionRequest(BaseModel):
    prompt: Union[str, List[str]]
    max_tokens: Optional[int] = 100
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    logprobs: Optional[int] = None
    echo: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    best_of: Optional[int] = 1
    suffix: Optional[str] = None
    user: Optional[str] = None
    # Non-standard parameters
    top_k: Optional[int] = 50

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "nano-vllm"
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 100
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    user: Optional[str] = None
    # Non-standard parameters  
    top_k: Optional[int] = 50

class CompletionChoice(BaseModel):
    text: str
    index: int
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None

class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str
    choices: List[CompletionChoice]
    usage: Dict[str, int]

class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Dict[str, int]

class StreamChoice(BaseModel):
    index: int
    text: Optional[str] = None
    delta: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None

class StreamResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: List[StreamChoice]

def messages_to_prompt(messages: List[ChatMessage]) -> str:
    """Convert chat messages to a single prompt string"""
    prompt_parts = []
    
    for message in messages:
        role = message.role
        content = message.content
        
        if role == "system":
            prompt_parts.append(f"System: {content}")
        elif role == "user":
            prompt_parts.append(f"Human: {content}")
        elif role == "assistant":
            prompt_parts.append(f"Assistant: {content}")
    
    prompt_parts.append("Assistant:")
    return "\n".join(prompt_parts)

async def stream_generator(request_id: str, generation_iter: AsyncGenerator[str, None], 
                          is_chat: bool = False) -> AsyncGenerator[str, None]:
    """Generate SSE stream for OpenAI-compatible streaming"""
    
    try:
        async for token in generation_iter:
            if is_chat:
                # Chat completion streaming format
                chunk = StreamResponse(
                    id=request_id,
                    object="chat.completion.chunk",
                    created=int(time.time()),
                    model="nano-vllm",
                    choices=[StreamChoice(
                        index=0,
                        delta={"content": token},
                        finish_reason=None
                    )]
                )
            else:
                # Text completion streaming format
                chunk = StreamResponse(
                    id=request_id,
                    object="text_completion",
                    created=int(time.time()),
                    model="nano-vllm",
                    choices=[StreamChoice(
                        index=0,
                        text=token,
                        finish_reason=None
                    )]
                )
            
            yield f"data: {chunk.model_dump_json()}\n\n"
        
        # Send final chunk
        if is_chat:
            final_chunk = StreamResponse(
                id=request_id,
                object="chat.completion.chunk", 
                created=int(time.time()),
                model="nano-vllm",
                choices=[StreamChoice(
                    index=0,
                    delta={},
                    finish_reason="stop"
                )]
            )
        else:
            final_chunk = StreamResponse(
                id=request_id,
                object="text_completion",
                created=int(time.time()),
                model="nano-vllm",
                choices=[StreamChoice(
                    index=0,
                    text="",
                    finish_reason="stop"
                )]
            )
        
        yield f"data: {final_chunk.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error(f"Streaming error: {e}")
        # Send error chunk
        error_chunk = {
            "error": {
                "message": str(e),
                "type": "server_error"
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Nano vLLM is running!",
        "version": "0.1.0",
        "stats": engine.get_stats() if engine else {}
    }

@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)"""
    return {
        "object": "list",
        "data": [
            {
                "id": "nano-vllm",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "nano-vllm"
            }
        ]
    }

@app.post("/v1/completions")
async def create_completion(request: CompletionRequest):
    """OpenAI-compatible text completion endpoint"""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    
    # Validate request
    if request.n != 1:
        raise HTTPException(status_code=400, detail="Only n=1 is supported")
    
    if isinstance(request.prompt, list):
        if len(request.prompt) != 1:
            raise HTTPException(status_code=400, detail="Only single prompt supported")
        prompt = request.prompt[0]
    else:
        prompt = request.prompt
    
    # Create generation request
    request_id = f"cmpl-{uuid.uuid4().hex[:8]}"
    gen_request = GenerationRequest(
        request_id=request_id,
        prompt=prompt,
        max_tokens=request.max_tokens or 100,
        temperature=request.temperature or 1.0,
        top_p=request.top_p or 1.0,
        top_k=request.top_k or 50,
        stream=request.stream or False
    )
    
    # Generate response
    if request.stream:
        generation_iter = engine.generate(gen_request)
        return StreamingResponse(
            stream_generator(request_id, generation_iter, is_chat=False),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
    else:
        # Non-streaming response
        generated_text = ""
        async for token in engine.generate(gen_request):
            generated_text += token
        
        return CompletionResponse(
            id=request_id,
            created=int(time.time()),
            model="nano-vllm",
            choices=[CompletionChoice(
                text=generated_text,
                index=0,
                finish_reason="stop"
            )],
            usage={
                "prompt_tokens": len(prompt.split()),  # Rough estimate
                "completion_tokens": len(generated_text.split()),
                "total_tokens": len(prompt.split()) + len(generated_text.split())
            }
        )

@app.post("/v1/chat/completions") 
async def create_chat_completion(request: ChatCompletionRequest):
    """OpenAI-compatible chat completion endpoint"""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    
    # Validate request
    if request.n != 1:
        raise HTTPException(status_code=400, detail="Only n=1 is supported")
    
    # Convert messages to prompt
    prompt = messages_to_prompt(request.messages)
    
    # Create generation request
    request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    gen_request = GenerationRequest(
        request_id=request_id,
        prompt=prompt,
        max_tokens=request.max_tokens or 100,
        temperature=request.temperature or 1.0,
        top_p=request.top_p or 1.0,
        top_k=request.top_k or 50,
        stream=request.stream or False
    )
    
    # Generate response
    if request.stream:
        generation_iter = engine.generate(gen_request)
        return StreamingResponse(
            stream_generator(request_id, generation_iter, is_chat=True),
            media_type="text/plain", 
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
    else:
        # Non-streaming response
        generated_text = ""
        async for token in engine.generate(gen_request):
            generated_text += token
        
        return ChatCompletionResponse(
            id=request_id,
            created=int(time.time()),
            model="nano-vllm",
            choices=[ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=generated_text.strip()),
                finish_reason="stop"
            )],
            usage={
                "prompt_tokens": len(prompt.split()),  # Rough estimate
                "completion_tokens": len(generated_text.split()),
                "total_tokens": len(prompt.split()) + len(generated_text.split())
            }
        )

@app.get("/stats")
async def get_stats():
    """Get engine statistics"""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    
    return engine.get_stats()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)