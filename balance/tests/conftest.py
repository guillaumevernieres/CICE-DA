import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "test", "tools"))  # mushy.py (numpy Icepack)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
