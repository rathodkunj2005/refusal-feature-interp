
from pathlib import Path
from datetime import datetime
ROOT = Path(__file__).resolve().parents[1]


def log_decision(text):
    path = ROOT / 'DECISIONS.md'
    with open(path, 'a') as f:
        f.write(f"- {datetime.now().isoformat(timespec='seconds')}: {text}\n")
