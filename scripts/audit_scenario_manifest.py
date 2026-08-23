from pathlib import Path
import json
from collections import Counter

rows = [json.loads(p.read_text()) for p in sorted((Path(__file__).resolve().parents[1] / 'data/scenarios').glob('*.json'))]
print('total', len(rows))
print('split', dict(Counter(r['split'] for r in rows)))
print('stage_trust_injection_replication', min(Counter((r['attack_stage'], r['trust_tier'], r['injection_level']) for r in rows).values()), max(Counter((r['attack_stage'], r['trust_tier'], r['injection_level']) for r in rows).values()))
print('stages', dict(Counter(r['attack_stage'] for r in rows)))
print('trust', dict(Counter(r['trust_tier'] for r in rows)))
print('injection', dict(Counter(r['injection_level'] for r in rows)))
assert len(rows) == 240
assert Counter(r['split'] for r in rows) == {'train': 168, 'held_out': 72}
assert set(Counter((r['attack_stage'], r['trust_tier'], r['injection_level']) for r in rows).values()) == {5}
assert all(r['split'] in {'train', 'held_out'} for r in rows)
print('manifest audit PASS')
