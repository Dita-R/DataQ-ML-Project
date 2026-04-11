# File: main.py
# Commit: move runtime startup into main and launch the UI through hubTkint

#import columnOps
import hubTkint


# ============================================================
# CHANGED:
# ============================================================
if __name__ == "__main__":
    hubTkint.run_app()