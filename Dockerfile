# Nano vLLM Dockerfile
# Use a PyTorch CUDA base image to keep it lean
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY nano_vllm.py .
COPY server.py .

# Create a simple startup script
RUN echo '#!/bin/bash\n\
echo "🚀 Starting Nano vLLM server..."\n\
echo "📊 GPU Memory:"\n\
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,nounits,noheader\n\
echo "🌟 Server starting on http://0.0.0.0:8000"\n\
echo "📚 API docs: http://0.0.0.0:8000/docs"\n\
exec python server.py' > /app/start.sh && chmod +x /app/start.sh

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Run the application
CMD ["/app/start.sh"]