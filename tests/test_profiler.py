from edgeseg.instrumentation.profiler import make_profiler
import torch


def test_profiler_writes_trace_for_enabled_cpu_run(tmp_path):
    trace_dir=tmp_path/'profile_rank1'
    with make_profiler(True, trace_dir, torch.device('cpu')) as profiler:
        for _ in range(6):
            torch.ones(4).sum()
            profiler.step()
    traces=list(trace_dir.glob('*.pt.trace.json'))
    assert traces
