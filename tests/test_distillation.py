import dataclasses
import json
from pathlib import Path
import numpy as np
import pytest

from model_distillation_gsm.distillation import DistillationConfig


def test_cuda_rng_checkpoint_states_are_normalized_to_cpu_source():
    source = Path(__file__).parents[1] / "src/model_distillation_gsm/distillation/training.py"
    text = source.read_text(encoding="utf-8")
    assert 'state.detach().cpu() for state in payload["cuda_rng_state"]' in text


def test_default_checkpoint_interval():
    assert DistillationConfig().checkpoint_interval==1000


def test_normalization_uses_only_absolute_standard_deviation_floor():
    torch=pytest.importorskip("torch")
    from types import SimpleNamespace
    from model_distillation_gsm.distillation.training import _normalization
    class Target:
        def draw_torch(self,*,samples,iteration,device,dtype):
            return torch.tensor([[1e12,4.],[1e12+2.,4.]],device=device,dtype=dtype)
    mean,std=_normalization(Target(),SimpleNamespace(normalization_samples=2),torch.device("cpu"),torch.float64)
    assert torch.equal(mean,torch.tensor([1e12+1.,4.],dtype=torch.float64))
    assert torch.equal(std,torch.tensor([1.,1e-12],dtype=torch.float64))


def test_batched_evaluator_matches_numpy_reference():
    torch=pytest.importorskip("torch")
    from model_distillation_gsm.distillation import BatchedVEVPEvaluator
    from model_distillation_gsm.mechanics import embed_parameters, solve_history
    from model_distillation_gsm.protocols import build_protocol_grids,build_t1_t5_virgin_protocol
    from types import SimpleNamespace
    truth=np.array([.7,.28,80.,.035,.1,.16,.3]); curve=build_protocol_grids(build_t1_t5_virgin_protocol()).tests[4]; selected=np.arange(0,len(curve.time),7)
    data=SimpleNamespace(key=curve.key,integration_time=curve.time,integration_strain=curve.strain,measurement_indices=selected)
    evaluator=BatchedVEVPEvaluator((data,),device="cpu",dtype=torch.float64); actual=evaluator(torch.tensor(truth[None,:],dtype=torch.float64)).detach().numpy()[0]
    mapping=dict(zip(evaluator.parameter_names,truth,strict=True)); expected=solve_history(curve.time,curve.strain,embed_parameters("VEVP",mapping),"UT").observable[selected]
    np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=2e-13)


def test_batched_evaluator_matches_numpy_on_all_nine_paper_curves():
    """Focused VEVP equivalence test over every integration-grid trajectory."""
    torch=pytest.importorskip("torch")
    from model_distillation_gsm.distillation import BatchedVEVPEvaluator
    from model_distillation_gsm.mechanics import embed_parameters, solve_history
    from model_distillation_gsm.protocols import build_protocol_grids,build_t1_t5_virgin_protocol
    from types import SimpleNamespace
    truth=np.array([.7,.28,80.,.035,.1,.16,.3])
    curves=build_protocol_grids(build_t1_t5_virgin_protocol()).tests
    datasets=tuple(SimpleNamespace(key=curve.key,integration_time=curve.time,integration_strain=curve.strain,measurement_indices=np.arange(len(curve.time))) for curve in curves)
    evaluator=BatchedVEVPEvaluator(datasets,device="cpu",dtype=torch.float64)
    actual=evaluator(torch.tensor(truth[None,:],dtype=torch.float64)).detach().numpy()[0]
    parameters=embed_parameters("VEVP",dict(zip(evaluator.parameter_names,truth,strict=True)))
    expected=np.concatenate([solve_history(curve.time,curve.strain,parameters,curve.mode).observable for curve in curves])
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=3e-13)


def test_reduced_evaluators_accept_exact_candidate_dimensions():
    torch=pytest.importorskip("torch")
    from model_distillation_gsm.distillation import REDUCED_PARAMETER_FIELDS, ReducedVEVPEvaluator
    from model_distillation_gsm.protocols import build_protocol_grids,build_t1_t5_virgin_protocol
    from types import SimpleNamespace
    curves=build_protocol_grids(build_t1_t5_virgin_protocol()).tests
    datasets=tuple(SimpleNamespace(key=curve.key,integration_time=curve.time,integration_strain=curve.strain,measurement_indices=np.arange(0,len(curve.time),17)) for curve in curves)
    nominal={"G":.7,"G_mw_0":.28,"g_mw_0":80.,"sigma_y":.035,"H_iso":.1,"H_kin":.16,"eta_p":.3}
    for label,names in REDUCED_PARAMETER_FIELDS.items():
        evaluator=ReducedVEVPEvaluator(datasets,candidate_class=label,device="cpu",dtype="float64")
        values=torch.tensor([[nominal[name] for name in names]],dtype=torch.float64)
        response=evaluator(values)
        assert response.shape==(1,sum(evaluator.curve_sizes))
        assert torch.isfinite(response).all()


def test_custom_candidate_parameter_subset():
    torch=pytest.importorskip("torch")
    from model_distillation_gsm.distillation import ReducedVEVPEvaluator
    from model_distillation_gsm.protocols import build_protocol_grids,build_t1_t5_virgin_protocol
    from types import SimpleNamespace
    curve=build_protocol_grids(build_t1_t5_virgin_protocol()).tests[0]
    data=SimpleNamespace(key=curve.key,integration_time=curve.time,integration_strain=curve.strain,measurement_indices=np.arange(0,len(curve.time),17))
    evaluator=ReducedVEVPEvaluator((data,),parameter_names=("G","sigma_y","H_iso"),device="cpu",dtype="float64")
    response=evaluator(torch.tensor([[.7,.035,.1]],dtype=torch.float64))
    assert evaluator.candidate_class == "CUSTOM"
    assert evaluator.parameter_names == ("G","sigma_y","H_iso")
    assert torch.isfinite(response).all()


def test_training_writes_resumable_checkpoints(tmp_path):
    torch=pytest.importorskip("torch"); pytest.importorskip("normflows")
    from model_distillation_gsm.distillation.training import train_distillation
    class Target:
        contract={"mode":"test"}
        def draw_torch(self,*,samples,iteration,device,dtype):
            generator=torch.Generator(device=device).manual_seed(100+iteration); return torch.randn((samples,3),generator=generator,device=device,dtype=dtype)
    class Evaluator:
        curve_sizes=(3,)
        parameter_names=("p0", "p1", "p2")
        def __call__(self,p): return p[:,:3]
    config=DistillationConfig(iterations=2,function_samples=4,flow_layers=1,critic_layers=1,critic_steps=1,normalization_samples=8,checkpoint_interval=1,checkpoint_parameter_samples=6,print_interval=10,device="cpu")
    train_distillation(target_sampler=Target(),evaluator=Evaluator(),output_dir=tmp_path,config=config)
    assert (tmp_path/"checkpoints/iteration_00000001/training_state.pt").is_file()
    assert (tmp_path/"checkpoints/iteration_00000002/parameter_samples.npz").is_file()
    manifest=json.loads((tmp_path/"manifest.json").read_text())
    assert manifest["completed_iterations"] == 2
    assert manifest["checkpoint_interval"] == 1
    assert manifest["optimizer_contract"] == {"flow":{"name":"RMSprop"},"critics":{"name":"AdamW","betas":[0.0,0.9]}}
    payload=torch.load(tmp_path/"checkpoints/iteration_00000002/training_state.pt",map_location="cpu")
    assert "critic_scheduler" in payload
    resumed=dataclasses.replace(config,iterations=3)
    train_distillation(target_sampler=Target(),evaluator=Evaluator(),output_dir=tmp_path,config=resumed,resume_from=tmp_path/"checkpoints/iteration_00000002")
    assert (tmp_path/"checkpoints/iteration_00000003/training_state.pt").is_file()
