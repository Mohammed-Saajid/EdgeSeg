from edgeseg.instrumentation import tracker as tracker_module
from edgeseg.instrumentation.tracker import Tracker


def test_artifact_upload_deduplicates_same_file_version(tmp_path, monkeypatch):
    uploads=[]
    monkeypatch.setattr(tracker_module.mlflow, 'log_artifact',
                        lambda path, artifact_path=None: uploads.append((path, artifact_path)))
    tracker=Tracker.__new__(Tracker)
    tracker._uploaded=set()
    path=tmp_path/'latest.pt'
    path.write_bytes(b'checkpoint one')
    tracker.artifact(path)
    tracker.artifact(path)
    path.write_bytes(b'checkpoint two, new size')
    tracker.artifact(path)
    assert len(uploads) == 2
