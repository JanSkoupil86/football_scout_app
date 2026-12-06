"""Independent women's league reference, fail-closed matching and preview settings."""
from pathlib import Path
import re
import pandas as pd
ROOT = Path(__file__).resolve().parent
WOMEN_BETA = 0.020  # provisional; not a validated transfer coefficient
WOMEN_META = ROOT / 'women-league-meta.json'
WOMEN_TIERS = ROOT / 'wyscout_women_league_tiers.csv'
WOMEN_MAPPING = ROOT / 'wyscout_women_league_mapping.csv'
MEN_TIERS = ROOT / 'wyscout_league_tiers_v8_reference.csv'
SEASON = re.compile(r'(?<!\S)\d{4}(?:\s*[-/\u2010-\u2015\u2212]\s*(?:\d{2}|\d{4}))?$')

def competition(label):
    return SEASON.sub('', str(label).strip()).strip()

def women_lookup(labels, mapping_path=WOMEN_MAPPING):
    columns = ['League', 'opta_name', 'rating', 'rank', 'confidence']
    try:
        ref = pd.read_csv(mapping_path).set_index('Wyscout competition (season removed)', verify_integrity=True)
    except (OSError, ValueError, KeyError):
        return pd.DataFrame(columns=columns)
    rows = []
    for label in labels:
        key = competition(label)
        if key in ref.index:
            row = ref.loc[key]
            rows.append(dict(League=label, opta_name=row['leagueName'], rating=float(row['seasonAverageRating']), rank=row['globalRank'], confidence=1.0))
    return pd.DataFrame(rows, columns=columns)

def women_tier_reference(labels, mapping_path=WOMEN_MAPPING):
    """Exact competition identities, extended to new season labels only."""
    ref = pd.read_csv(mapping_path).set_index('Wyscout competition (season removed)', verify_integrity=True)
    labels = list(dict.fromkeys(str(x) for x in labels))
    result = pd.DataFrame(index=pd.Index(labels, name='Wyscout league (exact)'))
    result['Sporting tier'] = [ref['Sporting tier'].get(competition(x), float('nan')) for x in labels]
    return result

def dataset_conflicts(labels, women):
    """Flag known opposite-workspace competitions; unknown is not a gender inference."""
    wm = set(pd.read_csv(WOMEN_MAPPING)['Wyscout competition (season removed)'])
    mm = {competition(x) for x in pd.read_csv(MEN_TIERS)['Wyscout league (exact)']}
    opposite = (mm - wm) if women else (wm - mm)
    return sorted({str(x) for x in labels if competition(x) in opposite})
