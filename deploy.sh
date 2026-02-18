#!/bin/bash

set -e  # Exit on any error

echo "🚀 NANO vLLM DEPLOYMENT SCRIPT"
echo "================================"

PROJECT_DIR="/home/xtt/githubProjects/nano-vllm"
cd "$PROJECT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

log_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

log_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

log_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Function to wait for pod to be ready
wait_for_pod_ready() {
    local app_label=$1
    local namespace=${2:-default}
    local timeout=${3:-180}
    
    log_info "Waiting for pod with label app=$app_label to be ready..."
    
    if kubectl wait --for=condition=ready pod -l app="$app_label" -n "$namespace" --timeout="${timeout}s"; then
        log_success "Pod is ready!"
        return 0
    else
        log_error "Pod failed to become ready within $timeout seconds"
        kubectl get pods -l app="$app_label" -n "$namespace"
        kubectl describe pods -l app="$app_label" -n "$namespace"
        return 1
    fi
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check kubectl
    if ! command -v kubectl &> /dev/null; then
        log_error "kubectl not found! Please install kubectl."
        exit 1
    fi
    
    # Check docker
    if ! command -v docker &> /dev/null; then
        log_error "docker not found! Please install docker."
        exit 1
    fi
    
    # Check K3s cluster
    if ! kubectl cluster-info &> /dev/null; then
        log_error "Cannot connect to Kubernetes cluster! Please check K3s status."
        exit 1
    fi
    
    log_success "Prerequisites check passed"
}

# Run tests
run_tests() {
    log_info "Running tests..."
    
    if source venv/bin/activate && python test_simple.py; then
        log_success "Tests passed!"
    else
        log_error "Tests failed! Stopping deployment."
        exit 1
    fi
}

# Build Docker images
build_images() {
    log_info "Building Docker images..."
    
    # Build CPU version (faster)
    log_info "Building CPU version..."
    if sudo docker build -f Dockerfile.cpu -t nano-vllm:cpu .; then
        log_success "CPU image built successfully"
    else
        log_error "CPU image build failed"
        return 1
    fi
    
    # Build GPU version (slower, optional)
    if [ "${BUILD_GPU:-}" = "true" ]; then
        log_info "Building GPU version..."
        if sudo docker build -t nano-vllm:latest .; then
            log_success "GPU image built successfully"
        else
            log_warning "GPU image build failed, continuing with CPU version"
        fi
    else
        log_info "Skipping GPU build (set BUILD_GPU=true to enable)"
    fi
}

# Import images to containerd (for K3s)
import_images() {
    log_info "Importing images to containerd..."
    
    # Save and import CPU image
    sudo docker save nano-vllm:cpu | sudo k3s ctr images import -
    log_success "CPU image imported to K3s"
    
    # Import GPU image if it exists
    if sudo docker image inspect nano-vllm:latest &> /dev/null; then
        sudo docker save nano-vllm:latest | sudo k3s ctr images import -
        log_success "GPU image imported to K3s"
    fi
}

# Deploy to K3s
deploy_to_k3s() {
    log_info "Deploying to K3s cluster..."
    
    # Create namespace (optional)
    # kubectl apply -f k8s/namespace.yaml || true
    
    # Deploy CPU version first for testing
    log_info "Deploying CPU version..."
    kubectl apply -f k8s/deployment-cpu.yaml
    
    # Wait for CPU deployment
    if wait_for_pod_ready "nano-vllm-cpu" "default" 300; then
        log_success "CPU deployment is ready!"
        
        # Test the service
        log_info "Testing CPU service..."
        if test_service "nano-vllm-cpu-service" "30081"; then
            log_success "CPU service is working!"
        else
            log_warning "CPU service test failed"
        fi
    else
        log_error "CPU deployment failed"
        return 1
    fi
    
    # Deploy GPU version if requested and image exists
    if [ "${DEPLOY_GPU:-}" = "true" ] && sudo docker image inspect nano-vllm:latest &> /dev/null; then
        log_info "Deploying GPU version..."
        kubectl apply -f k8s/deployment.yaml
        
        if wait_for_pod_ready "nano-vllm" "default" 600; then
            log_success "GPU deployment is ready!"
            
            # Test the GPU service
            log_info "Testing GPU service..."
            if test_service "nano-vllm-service" "30080"; then
                log_success "GPU service is working!"
            else
                log_warning "GPU service test failed"
            fi
        else
            log_warning "GPU deployment failed"
        fi
    fi
}

# Test service endpoints
test_service() {
    local service_name=$1
    local node_port=$2
    local max_attempts=5
    
    log_info "Testing service $service_name on port $node_port..."
    
    for i in $(seq 1 $max_attempts); do
        log_info "Attempt $i/$max_attempts..."
        
        if curl -f -s "http://localhost:$node_port/" > /dev/null; then
            log_success "Service responded successfully!"
            
            # Test specific endpoints
            echo "Testing endpoints:"
            curl -s "http://localhost:$node_port/" | jq -r '.message // "No message field"' || echo "Health check: OK"
            
            # Test completions endpoint
            if curl -X POST -H "Content-Type: application/json" \
                -d '{"prompt":"Hello","max_tokens":5,"temperature":0.1}' \
                -f -s "http://localhost:$node_port/v1/completions" > /dev/null; then
                echo "✅ Completions endpoint: OK"
            else
                echo "⚠️  Completions endpoint: Failed"
            fi
            
            return 0
        else
            log_warning "Service not responding, waiting..."
            sleep 10
        fi
    done
    
    log_error "Service test failed after $max_attempts attempts"
    return 1
}

# Show deployment status
show_status() {
    echo ""
    log_info "Deployment Status:"
    echo "=================="
    
    kubectl get pods -l app=nano-vllm-cpu -o wide
    kubectl get pods -l app=nano-vllm -o wide || true
    
    echo ""
    kubectl get services -l app=nano-vllm-cpu
    kubectl get services -l app=nano-vllm || true
    
    echo ""
    log_info "Available endpoints:"
    echo "CPU version: http://localhost:30081"
    echo "GPU version: http://localhost:30080 (if deployed)"
    echo ""
    echo "API documentation: http://localhost:30081/docs"
    echo ""
    echo "Test with curl:"
    echo 'curl -X POST http://localhost:30081/v1/completions \'
    echo '  -H "Content-Type: application/json" \'
    echo '  -d '\''{"prompt":"The future of AI is","max_tokens":20,"temperature":0.8}'\'''
}

# Cleanup function
cleanup() {
    if [ "${CLEANUP:-}" = "true" ]; then
        log_info "Cleaning up deployments..."
        kubectl delete -f k8s/deployment-cpu.yaml --ignore-not-found=true
        kubectl delete -f k8s/deployment.yaml --ignore-not-found=true || true
        log_success "Cleanup completed"
    fi
}

# Main execution
main() {
    # Parse command line arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --build-gpu)
                BUILD_GPU=true
                shift
                ;;
            --deploy-gpu)
                DEPLOY_GPU=true
                shift
                ;;
            --cleanup)
                CLEANUP=true
                shift
                ;;
            --tests-only)
                TESTS_ONLY=true
                shift
                ;;
            -h|--help)
                echo "Usage: $0 [options]"
                echo "Options:"
                echo "  --build-gpu     Build GPU version (slower)"
                echo "  --deploy-gpu    Deploy GPU version"
                echo "  --cleanup       Clean up deployments"
                echo "  --tests-only    Only run tests, don't deploy"
                echo "  -h, --help      Show this help"
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                exit 1
                ;;
        esac
    done
    
    # Trap for cleanup
    trap cleanup EXIT
    
    check_prerequisites
    run_tests
    
    if [ "${TESTS_ONLY:-}" = "true" ]; then
        log_success "Tests completed successfully!"
        exit 0
    fi
    
    build_images
    import_images
    deploy_to_k3s
    show_status
    
    log_success "Deployment completed! 🎉"
    log_info "Check the endpoints above to test your deployment."
}

# Run main function
main "$@"