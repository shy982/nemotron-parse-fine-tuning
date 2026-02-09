#!/bin/bash
# =============================================================================
# Nemotron Parse v1.1 Fine-tuning with NeMo Automodel Docker
# =============================================================================
#
# PREREQUISITES:
# 1. Get your NGC API Key from: https://ngc.nvidia.com/setup/api-key
# 2. Set it as an environment variable:
#    export NGC_API_KEY="your_api_key_here"
#
# USAGE:
#   ./run_docker.sh --train-funsd         # Fine-tune on FUNSD dataset
#   ./run_docker.sh --train               # Fine-tune on CORD-v2 dataset
#   ./run_docker.sh --shell               # Interactive shell
#   ./run_docker.sh --inference --image_path /data/doc.png
#
# =============================================================================

set -e

# Container configuration
CONTAINER_IMAGE="nvcr.io/nvidia/nemo-automodel:25.11.00"
CONTAINER_NAME="nemotron-parse-finetune"

# Parse arguments
API_KEY=""
RUN_MODE="train-funsd"
CONFIG_FILE=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --api-key)
            API_KEY="$2"
            shift 2
            ;;
        --train-funsd)
            RUN_MODE="train-funsd"
            CONFIG_FILE="config/nemotron_parse_v1_1_funsd.yaml"
            shift
            ;;
        --train)
            RUN_MODE="train"
            CONFIG_FILE="config/nemotron_parse_v1_1_cord_v2.yaml"
            shift
            ;;
        --inference)
            RUN_MODE="inference"
            shift
            ;;
        --shell)
            RUN_MODE="shell"
            shift
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Set default config if not specified
if [ -z "$CONFIG_FILE" ]; then
    if [ "$RUN_MODE" == "train-funsd" ]; then
        CONFIG_FILE="config/nemotron_parse_v1_1_funsd.yaml"
    elif [ "$RUN_MODE" == "train" ]; then
        CONFIG_FILE="config/nemotron_parse_v1_1_cord_v2.yaml"
    fi
fi

# Get API key
if [ -z "$API_KEY" ]; then
    if [ -n "$NGC_API_KEY" ]; then
        API_KEY="$NGC_API_KEY"
    elif [ -f ~/.ngc_api_key ]; then
        API_KEY=$(cat ~/.ngc_api_key)
    elif [ -f .ngc_api_key ]; then
        API_KEY=$(cat .ngc_api_key)
    fi
fi

if [ -z "$API_KEY" ]; then
    echo "============================================================"
    echo "  ERROR: NGC API Key not found!"
    echo "============================================================"
    echo ""
    echo "Get your key at: https://ngc.nvidia.com/setup/api-key"
    echo ""
    echo "Then set it:"
    echo "  export NGC_API_KEY=\"your_key_here\""
    echo "  # or"
    echo "  echo \"your_key_here\" > ~/.ngc_api_key"
    echo "============================================================"
    exit 1
fi

# Login and pull
echo "🔐 Logging in to NGC registry..."
echo "$API_KEY" | docker login nvcr.io --username '$oauthtoken' --password-stdin

echo "📦 Pulling NeMo Automodel container..."
docker pull $CONTAINER_IMAGE

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$PROJECT_DIR/funsd_checkpoints"
mkdir -p "$PROJECT_DIR/vlm_checkpoints"
mkdir -p "$PROJECT_DIR/data"

echo ""
echo "============================================================"
echo "  Nemotron Parse Fine-tuning"
echo "============================================================"
echo "  Container: $CONTAINER_IMAGE"
echo "  Mode: $RUN_MODE"
if [ -n "$CONFIG_FILE" ]; then
    echo "  Config: $CONFIG_FILE"
fi
echo "============================================================"
echo ""

# Container setup script (shared across modes)
SETUP_SCRIPT='
echo "🔧 Setting up container..."

# Move aside the old Automodel so our editable install takes priority
if [ -d "/opt/Automodel" ] && [ ! -d "/opt/Automodel.bak" ]; then
    mv /opt/Automodel /opt/Automodel.bak
    echo "  Moved /opt/Automodel → /opt/Automodel.bak"
fi

# Clone and install Automodel in editable mode
if [ ! -d "/workspace/Automodel" ]; then
    echo "📥 Cloning NeMo Automodel..."
    git clone https://github.com/NVIDIA-NeMo/Automodel.git /workspace/Automodel
fi
python -m pip install -q -e /workspace/Automodel
echo "  Installed Automodel (editable)"

# Install additional dependencies
python -m pip install -q --upgrade "mistral_common>=1.5.0" albumentations
echo "  Installed mistral_common + albumentations"
'

case $RUN_MODE in
    train-funsd|train)
        docker run --rm -it \
            --gpus all \
            --shm-size=16g \
            --ulimit memlock=-1 \
            --ulimit stack=67108864 \
            -v "$PROJECT_DIR":/workspace/nemotron-parse \
            -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
            -w /workspace \
            --name $CONTAINER_NAME \
            $CONTAINER_IMAGE \
            bash -c "
                $SETUP_SCRIPT
                cd /workspace/Automodel
                echo '🚀 Starting training...'
                python examples/vlm_finetune/finetune.py \
                    --config /workspace/nemotron-parse/$CONFIG_FILE \
                    $EXTRA_ARGS
            "
        ;;
    
    inference)
        docker run --rm -it \
            --gpus all \
            --shm-size=8gb \
            -v "$PROJECT_DIR":/workspace/nemotron-parse \
            -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
            -w /workspace/nemotron-parse \
            --name $CONTAINER_NAME \
            $CONTAINER_IMAGE \
            python inference.py $EXTRA_ARGS
        ;;
    
    shell)
        docker run --rm -it \
            --gpus all \
            --shm-size=16g \
            --ulimit memlock=-1 \
            --ulimit stack=67108864 \
            -v "$PROJECT_DIR":/workspace/nemotron-parse \
            -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
            -w /workspace \
            --name $CONTAINER_NAME \
            $CONTAINER_IMAGE \
            bash -c "
                $SETUP_SCRIPT
                echo ''
                echo '============================================================'
                echo '  Shell ready! Run training with:'
                echo '  cd /workspace/Automodel'
                echo '  python examples/vlm_finetune/finetune.py --config /workspace/nemotron-parse/config/nemotron_parse_v1_1_funsd.yaml'
                echo '============================================================'
                echo ''
                exec /bin/bash
            "
        ;;
esac

echo ""
echo "✅ Done!"
