"""
MCQA Calibration Dataset Download Script
=========================================
Run this on your Mac (with internet access) to download the mcqa dataset.
Then upload the downloaded data to the devserver.

Usage:
    pip install huggingface_hub datasets
    python download_mcqa_dataset.py

After download, follow the instructions printed to upload to devserver.
"""

import os
import sys


def main():
    print("=" * 70)
    print("MCQA CALIBRATION DATASET DOWNLOAD")
    print("=" * 70)
    print()

    # Set download directory
    download_dir = os.path.expanduser("~/mcqa_dataset_download")
    os.makedirs(download_dir, exist_ok=True)
    print(f"Download directory: {download_dir}")
    print()

    # Check dependencies
    try:
        from datasets import load_dataset
        from huggingface_hub import snapshot_download
    except ImportError as e:
        print("ERROR: Missing dependencies!")
        print("Please install required packages:")
        print("  pip install huggingface_hub datasets")
        sys.exit(1)

    # Download using huggingface_hub
    print("Step 1: Downloading raw dataset files...")
    try:
        raw_path = snapshot_download(
            repo_id="aaronwzl/mcqa_calibration_dataset",
            repo_type="dataset",
            local_dir=os.path.join(download_dir, "mcqa_calibration_dataset"),
            local_dir_use_symlinks=False,
        )
        print(f"  ✓ Raw files downloaded to: {raw_path}")
    except Exception as e:
        print(f"  ✗ Error downloading raw files: {e}")
        sys.exit(1)

    # Also save in arrow format for datasets library compatibility
    print()
    print("Step 2: Converting to arrow format (for datasets library)...")
    try:
        dataset = load_dataset("aaronwzl/mcqa_calibration_dataset")
        arrow_path = os.path.join(download_dir, "mcqa_calibration_dataset_arrow")
        dataset.save_to_disk(arrow_path)
        print(f"  ✓ Arrow format saved to: {arrow_path}")
    except Exception as e:
        print(f"  ✗ Error converting to arrow format: {e}")
        print("  (This is optional, raw files should still work)")

    # Print dataset info
    print()
    print("Step 3: Dataset Info")
    try:
        print(f"  Splits: {list(dataset.keys())}")
        for split_name, split_data in dataset.items():
            print(f"  {split_name}: {len(split_data)} samples")
    except:
        pass

    print()
    print("=" * 70)
    print("DOWNLOAD COMPLETE!")
    print("=" * 70)
    print()
    print("NEXT STEPS:")
    print()
    print("1. Create a tarball:")
    print(f"   cd {download_dir}")
    print(
        "   tar -czvf mcqa_dataset.tar.gz mcqa_calibration_dataset mcqa_calibration_dataset_arrow"
    )
    print()
    print("2. Upload to devserver (replace 'devserver' with your hostname):")
    print(
        f"   scp {download_dir}/mcqa_dataset.tar.gz devserver:./data/"
    )
    print()
    print("3. On devserver, extract:")
    print("   cd ./data")
    print("   tar -xzvf mcqa_dataset.tar.gz")
    print()
    print("4. The dataset will be available at:")
    print(
        "   ./data/mcqa_calibration_dataset"
    )
    print(
        "   ./data/mcqa_calibration_dataset_arrow"
    )
    print()


if __name__ == "__main__":
    main()
