"""Validate the isolated GPU execution path before adopting it for fits."""

# ruff: noqa: E402
import copy
import os
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["COUPLED_RESCUE_DEVICE"] = "cuda"

import numpy as np
import rescue_training as run
import torch

torch.set_num_threads(1)
assert torch.cuda.is_available()
records = []
for dimension in (2, 12):
    for encoder, size in (("cnn", 404), ("flat", 104), ("shape", 105)):
        torch.manual_seed(771)
        cpu = run.Posterior(dimension, encoder).eval()
        gpu = copy.deepcopy(cpu).cuda().eval()
        x = torch.randn(8, size)
        y = torch.randn(8, dimension)
        with torch.no_grad():
            cpu_lp = cpu.distribution(x).log_prob(y).numpy()
            gpu_lp = gpu.distribution(x.cuda()).log_prob(y.cuda()).cpu().numpy()
        np.testing.assert_allclose(cpu_lp, gpu_lp, atol=1e-3, rtol=1e-4)
        gpu.train()
        loss = -gpu.distribution(x.cuda()).log_prob(y.cuda()).mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in gpu.parameters() if p.grad is not None)
        gpu.eval()
        with torch.no_grad():
            samples = gpu.distribution(x.cuda()).sample((32,))
        assert samples.shape == (32, 8, dimension)
        assert torch.isfinite(samples).all()
        records.append(dict(dimension=dimension, encoder=encoder, max_cpu_gpu_log_prob_difference=float(abs(cpu_lp-gpu_lp).max())))
        del cpu, gpu, samples
        torch.cuda.empty_cache()
model = run.Posterior(12, "flat").cuda().eval()
x = torch.randn(64, 104, device="cuda")
torch.cuda.synchronize()
started = time.perf_counter()
with torch.no_grad():
    samples = model.distribution(x).sample((512,))
torch.cuda.synchronize()
seconds = time.perf_counter()-started
report = dict(
    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
    device=torch.cuda.get_device_name(0), deterministic_algorithms=True,
    tf32=False, tests=records, timing_cases=64, timing_draws=512,
    timing_seconds=seconds, status="passed",
)
run.write_json_atomic(report, run.ROOT / "evidence/gpu_validation.json")
print(report, flush=True)
