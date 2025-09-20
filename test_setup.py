#!/usr/bin/env python3
"""
Test script to verify all dependencies are properly installed
"""

def test_imports():
    """Test that all required packages can be imported"""
    try:
        import faster_whisper
        print("✅ faster-whisper imported successfully")
    except ImportError as e:
        print(f"❌ faster-whisper import failed: {e}")
        return False
    
    try:
        import pyannote.audio
        print("✅ pyannote.audio imported successfully")
    except ImportError as e:
        print(f"❌ pyannote.audio import failed: {e}")
        return False
    
    try:
        import pandas
        print("✅ pandas imported successfully")
    except ImportError as e:
        print(f"❌ pandas import failed: {e}")
        return False
    
    try:
        import librosa
        print("✅ librosa imported successfully")
    except ImportError as e:
        print(f"❌ librosa import failed: {e}")
        return False
    
    try:
        import weasyprint
        print("✅ weasyprint imported successfully")
    except (ImportError, OSError) as e:
        print(f"⚠️  weasyprint import failed: {e}")
        print("   PDF generation will be disabled, but CSV and HTML will still work")
        # Don't return False - this is optional
    
    return True

def test_environment():
    """Test environment variables"""
    import os
    
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        print("✅ HF_TOKEN environment variable is set")
        return True
    else:
        print("⚠️  HF_TOKEN environment variable is not set")
        print("   You'll need to set this to use pyannote.audio")
        print("   Get a token from: https://huggingface.co/settings/tokens")
        print("   Then run: export HF_TOKEN=hf_your_token_here")
        return False

def main():
    print("🧪 Testing Class Scribe Setup...")
    print("=" * 50)
    
    imports_ok = test_imports()
    env_ok = test_environment()
    
    print("=" * 50)
    if imports_ok and env_ok:
        print("🎉 All tests passed! Your setup is ready to go.")
        print("\nNext steps:")
        print("1. Get a Zoom recording (.m4a file)")
        print("2. Run: ./scribe.py your_recording.m4a --prof 'Prof. Staats'")
    elif imports_ok:
        print("⚠️  Dependencies are installed but HF_TOKEN is missing.")
        print("   Set your Hugging Face token and try again.")
    else:
        print("❌ Some dependencies failed to import.")
        print("   Try reinstalling: pip install -r requirements.txt")

if __name__ == "__main__":
    main()
