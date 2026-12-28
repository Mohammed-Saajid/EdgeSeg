import pytest
from edgeseg.instrumentation.system_monitor import SystemMonitor


def test_monitor_thread_stops_after_success_and_failure(tmp_path):
    monitor=SystemMonitor(tmp_path/'samples.jsonl', interval=.01)
    with monitor:
        pass
    assert not monitor.thread.is_alive()
    failed=SystemMonitor(tmp_path/'failed.jsonl', interval=.01)
    with pytest.raises(RuntimeError):
        with failed:
            raise RuntimeError('training failed')
    assert not failed.thread.is_alive()
    assert (tmp_path/'failed.jsonl').exists()
