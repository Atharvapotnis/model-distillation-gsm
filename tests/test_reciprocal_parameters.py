import dataclasses
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from model_distillation_gsm.distillation import DistillationConfig

ROOT = Path(__file__).resolve().parents[1]


def test_default_mapping_matches_both_public_configs():
    from model_distillation_gsm.config import DistillationConfig as StudyDistillationConfig
    assert DistillationConfig().reciprocal_parameters is False
    assert StudyDistillationConfig().reciprocal_parameters is False


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('cli, yaml_value, expected', [
    ([], None, False),
    ([], True, True),
    (['--no-reciprocal-parameters'], None, False),
    ([], False, False),
    (['--reciprocal-parameters'], False, True),
    (['--no-reciprocal-parameters'], True, False),
])
def test_cli_default_yaml_and_override(monkeypatch, tmp_path, cli, yaml_value, expected):
    args = ['pipeline', '--output-dir', str(tmp_path / 'run'), *cli]
    if yaml_value is not None:
        data = yaml.safe_load((ROOT / 'configs/production/vevp_balanced_reference.yaml').read_text())
        data['distillation']['reciprocal_parameters'] = yaml_value
        path = tmp_path / 'config.yaml'
        path.write_text(yaml.safe_dump(data))
        args += ['--config', str(path)]
    monkeypatch.setattr(sys, 'argv', args)
    assert script('run_full_pipeline')._arguments().reciprocal_parameters is expected


@pytest.mark.parametrize('value', ['false', 0, None])
def test_mapping_setting_rejects_nonbooleans(value):
    with pytest.raises(ValueError, match='must be a boolean'):
        DistillationConfig(reciprocal_parameters=value)


@pytest.mark.parametrize('value', [None, True, False])
def test_study_runner_forwards_mapping_choice(tmp_path, value):
    module = script('run_study_task')
    config = {
        'measurement_grid': {'resolved_config': 'grid.yaml'},
        'coordinate_partition': {'gp_observation_fraction': .7},
        'distillation': {} if value is None else {'reciprocal_parameters': value},
    }
    task = {'truth_class': 'VEVP', 'seeds': dict(
        observation_noise=1, calibration=1, gp_optimization=1, nf=1)}
    command = module._pipeline_command(package=ROOT, run_dir=tmp_path, task=task,
                                       candidate='VEVP', config=config, smoke=True)
    flag = '--reciprocal-parameters' if value is True else '--no-reciprocal-parameters'
    assert flag in command


def test_completed_study_rejects_different_mapping(tmp_path):
    module = script('run_study_task')
    (tmp_path / '03_distillation').mkdir()
    (tmp_path / '03_distillation/final_response_metrics.json').write_text('{}')
    # A legacy manifest has no mapping field and therefore means reciprocal=True.
    (tmp_path / 'run_manifest.json').write_text(json.dumps({
        'status': 'complete', 'configuration': {'effective': {'distillation': {}}}}))
    with pytest.raises(RuntimeError, match='different reciprocal_parameters'):
        module._run_pipeline(package=ROOT, run_dir=tmp_path, task={}, candidate='VEVP',
                             config={'distillation': {'reciprocal_parameters': False}}, smoke=False)


@pytest.mark.parametrize('reciprocal', [True, False])
def test_actual_map_gradient_and_checkpoint_resume(tmp_path, reciprocal):
    torch = pytest.importorskip('torch')
    pytest.importorskip('normflows')
    from model_distillation_gsm.distillation.training import train_distillation

    class Target:
        contract = {'mode': 'test'}

        def draw_torch(self, *, samples, iteration, device, dtype):
            generator = torch.Generator(device=device).manual_seed(100 + iteration)
            return torch.rand((samples, 3), generator=generator, device=device, dtype=dtype) + .5

    class Evaluator:
        parameter_names = ('sigma_y', 'G', 'g_mw_0')
        curve_sizes = (3,)

        def __call__(self, parameters):
            return parameters

    config = DistillationConfig(iterations=1, function_samples=4, flow_layers=1,
        critic_layers=1, critic_steps=1, normalization_samples=8,
        checkpoint_interval=1, checkpoint_parameter_samples=6, device='cpu',
        reciprocal_parameters=reciprocal)
    flow, _, _ = train_distillation(target_sampler=Target(), evaluator=Evaluator(),
                                    output_dir=tmp_path / 'split', config=config)
    final_map = flow.transforms[-1]
    z = torch.tensor([[.2, -.4, .6]], dtype=torch.float64, requires_grad=True)
    signs = torch.tensor([[-1., 1., -1.]] if reciprocal else [[1., 1., 1.]], dtype=z.dtype)
    y, log_det = final_map(z)
    torch.testing.assert_close(y, torch.exp(z * signs))
    torch.testing.assert_close(log_det, (z * signs).sum(1))
    inverse, inverse_log_det = final_map.inverse(y)
    torch.testing.assert_close(inverse, z)
    torch.testing.assert_close(inverse_log_det, -log_det)
    y.sum().backward()
    torch.testing.assert_close(z.grad, signs * y.detach())

    checkpoint = tmp_path / 'split/checkpoints/iteration_00000001'
    metadata = json.loads((checkpoint / 'checkpoint.json').read_text())
    assert metadata['config']['reciprocal_parameters'] is reciprocal
    if reciprocal:
        # Check backward compatibility with checkpoints created before this option.
        del metadata['config']['reciprocal_parameters']
        (checkpoint / 'checkpoint.json').write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match='different reciprocal_parameters'):
        train_distillation(target_sampler=Target(), evaluator=Evaluator(),
            output_dir=tmp_path / 'rejected', resume_from=checkpoint,
            config=dataclasses.replace(config, reciprocal_parameters=not reciprocal, iterations=2))

    continued = dataclasses.replace(config, iterations=2)
    train_distillation(target_sampler=Target(), evaluator=Evaluator(),
        output_dir=tmp_path / 'split', config=continued, resume_from=checkpoint)
    train_distillation(target_sampler=Target(), evaluator=Evaluator(),
        output_dir=tmp_path / 'whole', config=continued)
    split = np.load(tmp_path / 'split/checkpoints/iteration_00000002/parameter_samples.npz')['samples']
    whole = np.load(tmp_path / 'whole/checkpoints/iteration_00000002/parameter_samples.npz')['samples']
    np.testing.assert_array_equal(split, whole)
    saved_manifest = json.loads((tmp_path / 'split/manifest.json').read_text())
    assert saved_manifest['reciprocal_parameters'] is reciprocal
