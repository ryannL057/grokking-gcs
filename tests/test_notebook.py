import json
from pathlib import Path

import matplotlib
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def test_from_scratch_notebook_reproduces_the_saved_example(monkeypatch):
    monkeypatch.chdir(EXAMPLES)
    notebook = json.loads(Path('gcs_from_scratch.ipynb').read_text(encoding='utf-8'))
    expected = json.loads(Path('checkpoints/expected.json').read_text())
    state = {}
    with matplotlib.rc_context({'backend': 'Agg'}):
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                exec(''.join(cell['source']), state)
    assert state['difference'] <= expected['gcs_absolute_tolerance']
    for component, name in {'attn': 'attention', 'mlp': 'mlp'}.items():
        accuracy = state['test_accuracy'](state['reset'](component))
        assert accuracy == pytest.approx(expected[f'{name}_reset_accuracy'], abs=1e-12)
