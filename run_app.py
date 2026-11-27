"""
Launcher script for Camera Recommendation System Web Application.
"""
import os
import sys

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from app import app

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print("="*65)
    print("  📷 CAMERA RECOMMENDATION SYSTEM - ML WEB APPLICATION")
    print("="*65)
    print(f"  [+] Local Server URL: http://127.0.0.1:{port}")
    print("  [+] Machine Learning Engines Loaded & Ready")
    print("  [+] Press Ctrl+C to stop the server")
    print("="*65)
    app.run(host='127.0.0.1', port=port, debug=False)
