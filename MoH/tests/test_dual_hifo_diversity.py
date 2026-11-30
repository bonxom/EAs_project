"""Behavior-diverse selection inside the Dual-HiFo run flow (FakeLLM, no API)."""

import json
import pickle
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from deployment_fakes import FakeLLM
from dual_hifo import DualHiFoMoH
from omegaconf import OmegaConf
from utils.behavior import code_digest
from utils.behavior_population import BehaviorPopulation
from utils.dual_hifo import HiFoConfig
from utils.run_logger import RunLogger
from utils.utils import clean_code

from moh import MoH

TASK = 'tsp_gls-100'
CODES = [
    f'def update_edge_distance(edge_distance, local_opt_tour, edge_n_used):\n    return edge_distance + {i}'
    for i in range(5)
]
# Quality order: 1.0, 1.1, 1.2, 1.5, 2.0. Code 3 trades off the two instances.
VECTORS = [(0, 2), (0, 2.2), (0, 2.4), (3, 0), (4, 0)]


def make_dualhifo(tmp_path, *, mode='dual_hifo_independent', fraction=.34, pop_size=3):
    root = tmp_path / 'root'
    data = root / 'problems/tsp_gls/data/val'
    data.mkdir(parents=True)
    with (data / 'val_instance_data_sol_100.pkl').open('wb') as output:
        pickle.dump({key: list(range(8)) for key in
                     ('cost', 'distance_matrix', 'coordinate', 'optimal_tour')}, output)
    cfg = OmegaConf.create({
        'n_iterations': 1, 'pop_size': pop_size, 'seed': 0,
        'timeout': 2, 'optimizer_timeout': 10, 'max_eval_calls': 100,
        'population': {'diversity_fraction': fraction},
        'problem': {'problem_name': 'tsp_gls', 'problem_size': [100], 'threshold': {100: 9}},
        'dual_hifo': {'mode': mode},
    })
    with patch.object(MoH, 'init_prompts'), patch.object(MoH, 'init_meta_improver'), \
         patch('moh.RunLogger', return_value=RunLogger(str(tmp_path / 'run'))):
        obj = DualHiFoMoH(cfg, str(root), FakeLLM())
    obj.subtask_form = 'format'
    obj._cur_iter = 0
    obj.vectors = {clean_code(code): vector * 4 for code, vector in zip(CODES, VECTORS, strict=True)}

    def run(code, problem_type, mode_, stdout_path, *, result_path):
        identity = obj.subtask_pop.identities[problem_type]
        gaps = obj.vectors[clean_code(code)]
        payload = {
            'size': identity.size, 'mode': mode_, 'dataset_sha256': identity.dataset_sha256,
            'code_sha256': code_digest(code), 'indices': list(identity.indices),
            'seed': identity.seed, 'solver_settings': dict(identity.solver_settings),
            'count': len(gaps), 'status': 'ok', 'failures': 0,
            'mean_gap_pct': sum(gaps) / len(gaps),
            'instances': [{'gap_pct': gap, 'status': 'ok'} for gap in gaps],
        }
        Path(result_path).write_text(json.dumps(payload))
        return Mock(returncode=0)

    obj._run_code = Mock(side_effect=run)
    return obj


def events(obj):
    path = Path(obj.run_logger.output_dir) / 'dual_hifo_events.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()]


def survivor_codes(obj):
    return {entry['best_sol'] for entry in obj.subtask_pop.get_population(TASK)}


@pytest.mark.parametrize('mode', ['inner_hifo', 'dual_hifo_independent', 'dual_hifo_cross_level'])
def test_complementary_candidate_survives_in_dual_hifo(tmp_path, mode):
    obj = make_dualhifo(tmp_path, mode=mode)
    assert isinstance(obj.subtask_pop, BehaviorPopulation)
    for code in CODES[:4]:
        obj.evaluate_heuristic(code, TASK)

    assert clean_code(CODES[3]) in survivor_codes(obj)
    assert obj.subtask_pop.get_best_solution(TASK)['utility'] == 1.0
    assert obj.subtask_pop.get_subtask_size(TASK) == 3
    evaluated = [event for event in events(obj) if event.get('event') == 'evaluated']
    assert len(evaluated) == 4
    assert evaluated[-1]['behavior_diversity']['size'] == 3
    assert evaluated[-1]['population_policy'] == {
        'version': 'behavior-maxmin-log1p-v1', 'diversity_fraction': .34}


@pytest.mark.parametrize('mode', [
    'full_moh', 'inner_hifo', 'outer_hifo', 'dual_hifo_independent', 'dual_hifo_cross_level'])
def test_all_main_modes_use_behavior_population(tmp_path, mode):
    obj = make_dualhifo(tmp_path, mode=mode)
    assert isinstance(obj.subtask_pop, BehaviorPopulation)
    for code in CODES[:4]:
        obj.evaluate_heuristic(code, TASK)

    assert clean_code(CODES[3]) in survivor_codes(obj)
    assert obj.subtask_pop.get_subtask_size(TASK) == 3


def test_diversity_fraction_zero_is_quality_only_in_dual_hifo(tmp_path):
    obj = make_dualhifo(tmp_path, fraction=0)
    for code in CODES[:4]:
        obj.evaluate_heuristic(code, TASK)

    assert clean_code(CODES[3]) not in survivor_codes(obj)
    assert [entry['utility'] for entry in obj.subtask_pop.get_population(TASK)] == [1.0, 1.1, 1.2]


@pytest.mark.parametrize('mode', ['dual_hifo_global_rule', 'dual_hifo_global_bandit'])
def test_main_dual_hifo_rejects_removed_global_modes(mode):
    with pytest.raises(ValueError, match='Unsupported Dual-HiFo mode'):
        HiFoConfig(mode=mode)


def test_invalid_evaluation_does_not_crash_dual_hifo_or_enter_population(tmp_path):
    obj = make_dualhifo(tmp_path)
    original = obj._run_code.side_effect

    def run(*args, **kwargs):
        process = original(*args, **kwargs)
        path = Path(kwargs['result_path'])
        payload = json.loads(path.read_text())
        payload['failures'] = 1
        payload['instances'][0]['status'] = 'failed'
        path.write_text(json.dumps(payload))
        return process

    obj._run_code.side_effect = run
    assert obj.evaluate_heuristic(CODES[0], TASK) == 1e6
    assert obj.subtask_pop.get_subtask_size(TASK) == 0
    evaluated = [event for event in events(obj) if event.get('event') == 'evaluated']
    assert evaluated[-1]['utility'] == 1e6
    assert evaluated[-1]['behavior_diversity']['size'] == 0


def test_dualhifo_config_exposes_diversity_without_global_controller():
    from hydra import compose, initialize_config_dir

    config_dir = str(Path(__file__).resolve().parents[1] / 'cfg')
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name='dualhifo')

    assert cfg.population.diversity_fraction == 0.3
    assert cfg.dual_hifo.mode == 'dual_hifo_independent'
    assert 'global_controller' not in cfg.dual_hifo
