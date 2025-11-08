# --- main.py (This version is correct) ---

import sys
import os
import multiprocessing

# --- Robust Path Setup ---
# This block ensures that Python can find all the project modules (gui, core, etc.)
# by adding the project's root directory to the system path.
try:
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
except Exception:
    project_root = os.getcwd()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
# --- End of Path Setup ---

# Now that the path is correctly configured, this import will succeed.
from gui.app import ModernMLGUI

def main():
    """Main function to initialize and run the application."""
    try:
        app = ModernMLGUI()
        app.run()
    except Exception as e:
        print(f"A critical error occurred while running the application: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
    sys.exit(0)