"""The GridCast demo without the data download: our forecasts are in demo/bundle, the measurements are read from their publisher.

Run:  pip install -r demo/requirements.txt   then   streamlit run demo/streamlit_app.py --server.address 127.0.0.1
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gridcast.app import page  # noqa: E402

page(small=True)
