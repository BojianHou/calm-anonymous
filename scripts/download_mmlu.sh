#!/bin/bash
# Script to download and prepare MMLU dataset
#
# ⚠️ IMPORTANT: This script requires internet access!
# - Run this script on your MAC (which has internet)
# - Then sync the data to DevServer using dev-sync.sh
#
# DevServer has NO internet access and cannot download datasets directly.

set -e  # Exit on error

echo "=========================================="
echo "MMLU Dataset Download Script"
echo "=========================================="
echo ""

# Determine project directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="${PROJECT_DIR}/data/MMLU"

echo "Project directory: $PROJECT_DIR"
echo "Data will be saved to: $DATA_DIR"
echo ""

# Check if running on DevServer (no internet)
if [[ $(hostname) == *"devgpu"* ]] || [[ $(hostname) == *"devserver"* ]]; then
    echo "⚠️  ERROR: You are on DevServer which has NO internet access!"
    echo ""
    echo "Please run this script on your Mac instead:"
    echo "  1. On Mac: cd ~/Projects/bilevel_calibration"
    echo "  2. On Mac: ./scripts/download_mmlu_dataset.sh"
    echo "  3. On Mac: ./dev-sync.sh push"
    echo ""
    exit 1
fi

# Check if git is available
if ! command -v git &> /dev/null; then
    echo "ERROR: git is not installed. Please install git first."
    exit 1
fi

# Check if python3 is available
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 is not installed. Please install python3 first."
    exit 1
fi

echo "Checking required Python packages..."
python3 -c "import pandas" 2>/dev/null || {
    echo "Installing pandas..."
    pip3 install pandas
}

# Create data directory
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo ""
echo "=========================================="
echo "Step 1: Downloading MMLU dataset from GitHub"
echo "=========================================="
echo ""

# Clone MMLU repository (or update if exists)
if [ -d "test" ]; then
    echo "MMLU repository already exists. Updating..."
    cd test
    git pull
    cd ..
else
    echo "Cloning MMLU repository..."
    git clone https://github.com/hendrycks/test.git
fi

echo ""
echo "=========================================="
echo "Step 2: Organizing dataset structure"
echo "=========================================="
echo ""

# Create organized structure
mkdir -p dev
mkdir -p test_data

# Copy and organize files
echo "Copying dev files..."
if [ -d "test/dev" ]; then
    cp test/dev/*.csv dev/ 2>/dev/null || echo "No CSV files in test/dev"
fi

echo "Copying test files..."
if [ -d "test/test" ]; then
    cp test/test/*.csv test_data/ 2>/dev/null || echo "No CSV files in test/test"
fi

# Rename test_data to test (for compatibility with inference scripts)
if [ -d "test_data" ]; then
    rm -rf test_dir_backup 2>/dev/null || true
    [ -d "test_dir" ] && mv test_dir test_dir_backup
    mv test_data test_dir
    # Create symlink for convenience
    ln -sf test_dir test_csv
fi

echo ""
echo "=========================================="
echo "Step 3: Verifying dataset"
echo "=========================================="
echo ""

# Count files
DEV_COUNT=$(find dev -name "*.csv" 2>/dev/null | wc -l)
TEST_COUNT=$(find test_dir -name "*.csv" 2>/dev/null | wc -l)

echo "Dev files found: $DEV_COUNT"
echo "Test files found: $TEST_COUNT"

if [ "$DEV_COUNT" -gt 0 ] && [ "$TEST_COUNT" -gt 0 ]; then
    echo ""
    echo "✅ MMLU dataset downloaded and organized successfully!"
    echo ""
    echo "Dataset structure:"
    echo "  $DATA_DIR/"
    echo "  ├── dev/           ($DEV_COUNT CSV files)"
    echo "  └── test_dir/      ($TEST_COUNT CSV files)"
    echo ""
else
    echo ""
    echo "⚠️  Warning: Expected CSV files not found."
    echo "   This might be normal if the repository structure has changed."
    echo ""
    echo "Repository contents:"
    ls -la test/
fi

echo ""
echo "=========================================="
echo "Step 4: Data statistics"
echo "=========================================="
echo ""

# Show sample subjects
echo "Sample subjects available:"
find dev -name "*.csv" 2>/dev/null | head -5 | xargs -I {} basename {} | sed 's/_dev.csv//' | sed 's/^/  - /'

echo ""
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo ""

if [[ $(uname) == "Darwin" ]]; then
    # Running on Mac
    echo "✅ You are on Mac. Next steps:"
    echo ""
    echo "1. Sync data to DevServer:"
    echo "   cd $PROJECT_DIR"
    echo "   ./dev-sync.sh push"
    echo ""
    echo "2. On DevServer, update MMLU path in inference script if needed:"
    echo "   Edit: scripts/run_mmlu_inference.sh"
    echo "   Set: MMLU_DATA_DIR=\"${DATA_DIR}\""
    echo ""
    echo "3. Run inference with calibration:"
    echo "   ./scripts/run_mmlu_inference.sh"
else
    echo "Dataset downloaded to: $DATA_DIR"
    echo ""
    echo "If you need to transfer this to DevServer:"
    echo "  rsync -avz --progress $DATA_DIR/ devserver:./data/MMLU/"
fi

echo ""
echo "=========================================="
echo "Download complete!"
echo "=========================================="
