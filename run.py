"""
Main launcher for rPPG Heart Rate Monitoring System
Run this file to start the application
"""

import sys
from pathlib import Path

# Add src directory to Python path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

# Import and run main application
from main import main

if __name__ == "__main__":
    main()
