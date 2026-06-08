import re
import numpy as np
from collections import Counter

def normalize_parts(song):
    parts = re.findall(r"<([a-zA-Z]+_\d+)>", song)
    keywords = [
        'intro', 'verse', 'chorus', 'bridge', 'outro',
        'instrumental', 'interlude', 'solo'
    ]
    return [
        next((k for k in keywords if p.startswith(k)), 'other')
        for p in parts
    ]


def get_main_part(song):
    part_list = normalize_parts(song)

    if not part_list:
        return np.nan

    counts = Counter(part_list)
    valid_counts = {k: v for k, v in counts.items() if k != 'other'}

    if not valid_counts:
        return np.nan

    return max(valid_counts, key=valid_counts.get)