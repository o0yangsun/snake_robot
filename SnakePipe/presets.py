from pathlib import Path

BASE = Path(__file__).resolve().parent


def preset(path):
    # Local runs take precedence over the published reference parameters.
    if path.is_file():
        return path
    return BASE / 'presets' / path.absolute().relative_to(BASE / 'results')
