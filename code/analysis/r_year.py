"""Publication year for every SnTe paper ID: Starrydata2 'issued' field; DOI patterns for the other sources."""
import json, re, pandas as pd
P = pd.read_csv('data/sd/ThermoelectricMaterials_papers.csv.gz'); P['SID'] = P.SID.astype(str)
def _yr(s):
    try: return json.loads(s)['date_parts'][0][0]
    except Exception: return None
SD = dict(zip(P.SID, P.issued.map(_yr)))
def doi_year(doi):
    d = doi.lower()
    for pat in [r'10\.1002/[a-z]+\.(20\d\d)\d{4,}', r'\.(20[0-2]\d)\.\d', r'\((\d\d)\)', r'/s\d{5}-0(\d\d)-', r'/d(\d)[a-z]{2}\d', r'/c(\d)[a-z]{2}\d', r'\.(\d)([bc])\d{5}', r'(20[0-2]\d)']:
        m = re.search(pat, d)
        if m:
            g = m.group(1)
            if len(g) == 4: return int(g)
            if len(g) == 2: return 2000 + int(g)
            if pat.startswith(r'/d'): return 2020 + int(g)
            if pat.startswith(r'/c'): return 2010 + int(g)
            if pat.startswith(r'\.(\d)('): return (2020 if m.group(2) == 'c' else 2010) + int(g)
    return None
MANUAL = {'10.1088/2053-1591/ab3db8': 2019, '10.3390/molecules29204974': 2024, '10.1088/0256-307x/41/5/057301': 2024,
          '10.1088/1361-6463/ad2472': 2024, '10.3390/en17010190': 2024, '10.3390/ma14185416': 2021}
def year(sid):
    sid = str(sid)
    if sid in SD and SD[sid]: return SD[sid]
    d = sid.split(':', 1)[-1].lower() if ':' in sid else None
    return MANUAL.get(d) or (doi_year(d) if d else None)
