#!/usr/bin/env python3
"""
Setup script for Knowledge Graph Extraction with Personality Trait Modeling

This script helps set up the environment and install all required dependencies.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed:")
        print(f"  Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("✗ Python 3.8 or higher is required")
        print(f"  Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    else:
        print(f"✓ Python version {version.major}.{version.minor}.{version.micro} is compatible")
        return True

def install_dependencies():
    """Install required Python packages"""
    print("\nInstalling Python dependencies...")
    print("=" * 50)
    
    # Install basic requirements
    if not run_command("pip install -r requirements.txt", "Installing basic requirements"):
        return False
    
    # Install spaCy model
    if not run_command("python -m spacy download en_core_web_sm", "Downloading spaCy English model"):
        print("Warning: spaCy model download failed. You may need to install it manually.")
        print("Try: python -m spacy download en_core_web_sm")
    
    return True

def test_installation():
    """Test if the installation works correctly"""
    print("\nTesting installation...")
    print("=" * 30)
    
    try:
        # Test imports
        import spacy
        import networkx as nx
        import pandas as pd
        import numpy as np
        from textblob import TextBlob
        import nltk
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        print("✓ All required packages imported successfully")
        
        # Test spaCy model
        try:
            nlp = spacy.load("en_core_web_sm")
            print("✓ spaCy English model loaded successfully")
        except OSError:
            print("✗ spaCy English model not found")
            print("  Please run: python -m spacy download en_core_web_sm")
            return False
        
        # Test basic functionality
        from knowledge_graph_extractor import KnowledgeGraphExtractor
        extractor = KnowledgeGraphExtractor()
        print("✓ KnowledgeGraphExtractor initialized successfully")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("\nCreating directories...")
    directories = ["output", "data", "results"]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created directory: {directory}")
        else:
            print(f"✓ Directory already exists: {directory}")

def run_demo():
    """Run a quick demo to verify everything works"""
    print("\nRunning demo...")
    print("=" * 20)
    
    try:
        from knowledge_graph_extractor import KnowledgeGraphExtractor
        
        # Simple test text
        test_text = "John is a creative engineer. He works with Sarah, who is organized and methodical."
        
        extractor = KnowledgeGraphExtractor()
        graph = extractor.process_document(test_text)
        
        print(f"✓ Demo completed successfully")
        print(f"  Graph has {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")
        
        return True
        
    except Exception as e:
        print(f"✗ Demo failed: {e}")
        return False

def main():
    """Main setup function"""
    print("Knowledge Graph Extraction Setup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        print("\nPlease upgrade Python to version 3.8 or higher")
        return
    
    # Install dependencies
    if not install_dependencies():
        print("\nSetup failed during dependency installation")
        return
    
    # Create directories
    create_directories()
    
    # Test installation
    if not test_installation():
        print("\nSetup completed with warnings. Please check the error messages above.")
        return
    
    # Run demo
    if not run_demo():
        print("\nSetup completed but demo failed. Please check the installation.")
        return
    
    print("\n" + "=" * 50)
    print("SETUP COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    print("\nYou can now use the knowledge graph extraction system:")
    print("  python example_usage.py --demo")
    print("  python example_usage.py your_text_file.txt")
    print("  python advanced_analysis.py")
    print("\nFor more information, see README.md")

if __name__ == "__main__":
    main()
