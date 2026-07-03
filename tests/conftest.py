import sys
import os
# daeg-studio package itself
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
# sibling daeg repo (rich-telemetry integration tests)
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'daeg')))
