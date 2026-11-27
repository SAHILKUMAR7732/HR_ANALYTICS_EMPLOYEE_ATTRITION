"""
HR Analytics - Setup Data Script

Run this script to automatically download the IBM HR Analytics dataset
from Kaggle (requires Kaggle API credentials) or validate a manually
placed CSV file.

Usage:
    python setup_data.py
    python setup_data.py --kaggle   (use Kaggle API)
    python setup_data.py --check    (validate existing file)
"""

import os
import sys
import argparse


def check_existing_file(filepath='data/WA_Fn-UseC_-HR-Employee-Attrition.csv'):
    """Check if the dataset already exists and is valid."""
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return False

    try:
        import pandas as pd
        df = pd.read_csv(filepath)
        print(f"✅ Dataset found: {filepath}")
        print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns")

        required = ['Age', 'Attrition', 'Department', 'MonthlyIncome']
        missing = [c for c in required if c not in df.columns]
        if missing:
            print(f"⚠️  Missing expected columns: {missing}")
            return False
        print("   ✅ All required columns present")
        return True
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return False


def download_via_kaggle():
    """Download dataset using the Kaggle API."""
    try:
        import kaggle
    except ImportError:
        print("❌ Kaggle package not installed.")
        print("   Run: pip install kaggle")
        print("   Then place your kaggle.json in ~/.kaggle/ (Linux/Mac)")
        print("   or C:\\Users\\<username>\\.kaggle\\ (Windows)")
        return False

    try:
        print("📥 Downloading IBM HR Analytics dataset from Kaggle...")
        import subprocess
        subprocess.run([
            sys.executable, '-m', 'kaggle', 'datasets', 'download',
            '-d', 'pavansubhasht/ibm-hr-analytics-attrition-dataset',
            '-p', 'data/', '--unzip'
        ], check=True)
        print("✅ Dataset downloaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("\nManual download steps:")
        print("1. Visit: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset")
        print("2. Click Download")
        print("3. Extract ZIP and place CSV in data/ folder")
        return False


def print_instructions():
    """Print manual download instructions."""
    print("\n" + "="*60)
    print("📋 DATASET SETUP INSTRUCTIONS")
    print("="*60)
    print("\nThe IBM HR Analytics dataset is required for this project.")
    print("\nOption 1: Manual Download")
    print("   1. Go to: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset")
    print("   2. Create a free Kaggle account if needed")
    print("   3. Click the Download button")
    print("   4. Extract the ZIP file")
    print("   5. Copy 'WA_Fn-UseC_-HR-Employee-Attrition.csv' to the 'data/' folder")
    print("\nOption 2: Kaggle API")
    print("   pip install kaggle")
    print("   python setup_data.py --kaggle")
    print("\nOption 3: Use Synthetic Data (for demo/testing)")
    print("   The app automatically generates synthetic data if the real")
    print("   dataset is not found. The dashboard clearly labels synthetic data.")
    print("\n" + "="*60)


def main():
    parser = argparse.ArgumentParser(description='HR Analytics Dataset Setup')
    parser.add_argument('--kaggle', action='store_true', help='Download via Kaggle API')
    parser.add_argument('--check', action='store_true', help='Check existing file only')
    args = parser.parse_args()

    os.makedirs('data', exist_ok=True)

    if args.check:
        exists = check_existing_file()
        if exists:
            print("\n✅ Dataset is ready. Run: streamlit run app.py")
        else:
            print_instructions()
        return

    if args.kaggle:
        success = download_via_kaggle()
        if success:
            check_existing_file()
            print("\n✅ Setup complete. Run: streamlit run app.py")
        return

    # Default: check first, then show instructions
    print("🔍 Checking for existing dataset...")
    if check_existing_file():
        print("\n✅ Dataset ready. Run: streamlit run app.py")
    else:
        print_instructions()
        print("\n💡 Tip: The app works without the real dataset using synthetic data.")
        print("   Run: streamlit run app.py")


if __name__ == "__main__":
    main()
