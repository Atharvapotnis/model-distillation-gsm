import numpy as np
import pytest

from model_distillation_gsm.gp.samplers import FixedBankSampler, OnlineGPSampler


class FakeGP:
    def sample_latent(self, features, *, samples, seed):
        return np.random.default_rng(seed).normal(size=(samples,len(features)))
    def sample_predictive(self, features, noise, *, samples, seed):
        return self.sample_latent(features,samples=samples,seed=seed)+np.random.default_rng(seed+99).normal(scale=noise,size=(samples,len(features)))


def test_online_contract_and_iteration_draws_are_explicit():
    sampler=OnlineGPSampler((FakeGP(),FakeGP()),(np.zeros((3,4)),np.zeros((2,4))),1729)
    assert sampler.contract["mode"]=="online_gp" and not sampler.contract["stored_response_bank"]
    first=sampler.draw(samples=4,iteration=0); repeat=sampler.draw(samples=4,iteration=0); later=sampler.draw(samples=4,iteration=1)
    assert first.shape==(4,5); np.testing.assert_array_equal(first,repeat); assert not np.array_equal(first,later)


def test_predictive_requires_noise_and_differs_from_latent():
    with pytest.raises(ValueError,match="requires query noise"):
        OnlineGPSampler((FakeGP(),),(np.zeros((2,4)),),1,"predictive")
    latent=OnlineGPSampler((FakeGP(),),(np.zeros((2,4)),),1).draw(samples=3,iteration=0)
    predictive=OnlineGPSampler((FakeGP(),),(np.zeros((2,4)),),1,"predictive",(np.ones(2)*.1,)).draw(samples=3,iteration=0)
    assert not np.array_equal(latent,predictive)


def test_fixed_bank_contract_is_distinct():
    bank=np.arange(60.).reshape(12,5); sampler=FixedBankSampler(bank,10)
    assert sampler.contract["mode"]=="fixed_bank" and sampler.contract["stored_response_bank"]
    draw=sampler.draw(samples=7,iteration=2); assert draw.shape==(7,5)
    assert all(any(np.array_equal(row,source) for source in bank) for row in draw)


def test_exact_gp_is_zero_mean_ard_rbf_and_separates_posteriors():
    pytest.importorskip("torch"); pytest.importorskip("gpytorch")
    from model_distillation_gsm.gp import ExactGPConfig, fit_exact_f3_gp
    x=np.column_stack((np.linspace(0,1,12),np.linspace(0,1,12)**2)); y=np.sin(x[:,0]); noise=np.full(12,.05)
    fitted=fit_exact_f3_gp(x,y,noise,ExactGPConfig(iterations=3,starts=1,seed=4))
    assert fitted.metadata["backend"] == "gpytorch_exact_mll_ard_rbf"
    assert fitted.metadata["inference"] == "marginal_likelihood_point_estimation"
    assert fitted.metadata["mean"]=="zero" and len(fitted.metadata["ard_lengthscales_standardized"])==2
    assert fitted.metadata["outputscale_physical"] > 0.0
    latent_mean,latent_std=fitted.latent_moments(x); predictive_mean,predictive_std=fitted.predictive_moments(x,noise)
    np.testing.assert_allclose(latent_mean,predictive_mean); assert np.all(predictive_std>latent_std)
    a=fitted.sample_latent(x,samples=3,seed=9); b=fitted.sample_latent(x,samples=3,seed=9); c=fitted.sample_latent(x,samples=3,seed=10)
    np.testing.assert_array_equal(a,b); assert not np.array_equal(a,c)
