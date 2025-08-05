#!/usr/bin/env python3
"""
Script to update import statements after folder reorganization
Run this script from the project root directory
"""

import os
import re
import sys

def update_imports_in_file(file_path):
    """Update import statements in a Python file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # Update common import patterns
        replacements = [
            (r'from src.ml.ml_trainer import', 'from src.ml.ml_trainer import'),
            (r'import src.ml.ml_trainer', 'import src.ml.ml_trainer'),
            (r'from src.config import', 'from src.config import'),
            (r'import src.config', 'import src.config'),
            (r'from src.api.app import', 'from src.api.app import'),
            (r'import src.api.app', 'import src.api.app'),
        ]
        
        for pattern, replacement in replacements:
            content = re.sub(pattern, replacement, content)
        
        # Only write if content changed
        if content != original_content:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ Updated imports in: {file_path}")
            return True
        
        return False
        
    except Exception as e:
        print(f"❌ Error updating {file_path}: {e}")
        return False

def find_python_files(directory):
    """Find all Python files in directory"""
    python_files = []
    for root, dirs, files in os.walk(directory):
        # Skip certain directories
        skip_dirs = {'.git', '__pycache__', 'mlruns', 'logs', '.streamlit'}
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        
        for file in files:
            if file.endswith('.py'):
                python_files.append(os.path.join(root, file))
    
    return python_files

def main():
    """Main function to update all imports"""
    print("🔄 Updating import statements after folder reorganization...")
    
    project_root = "."
    if not os.path.exists(os.path.join(project_root, "src")):
        print("❌ Please run this script from the project root directory")
        sys.exit(1)
    
    python_files = find_python_files(project_root)
    updated_count = 0
    
    for file_path in python_files:
        if update_imports_in_file(file_path):
            updated_count += 1
    
    print(f"\n✨ Import update complete!")
    print(f"📊 Files processed: {len(python_files)}")
    print(f"📝 Files updated: {updated_count}")
    
    if updated_count > 0:
        print("\n🔧 Next steps:")
        print("1. Test your applications to ensure imports work correctly")
        print("2. Update any remaining manual import statements")
        print("3. Run tests to verify functionality")

if __name__ == "__main__":
    main()
