# If the separately licensed demonstration records are absent, open an empty intake workspace.
import os
from pathlib import Path
if not (Path(__file__).parent / 'remf_app/research_bundle/demo.csv').is_file():
    os.environ.setdefault('REMF_DESKTOP_MODE', 'enterprise')
from remf_app.web import create_app
app = create_app()
