import math
from pathlib import Path
import mlflow

class Tracker:
    def __init__(self, experiment: str, config: dict, parent_run_id=None):
        mlflow.set_experiment(experiment)
        tags = {'parent_run_id': parent_run_id} if parent_run_id else None
        self.run = mlflow.start_run(tags=tags)
        self._uploaded = set()
        mlflow.log_params({k: str(v) for k,v in config.items()})

    def metrics(self, values, step):
        mlflow.log_metrics({k: float(v) for k,v in values.items() if math.isfinite(float(v))}, step=step)

    def artifact(self, path, artifact_path=None):
        path = str(path)
        stat = Path(path).stat()
        key = (path, artifact_path, stat.st_size, stat.st_mtime_ns)
        if key in self._uploaded:
            return
        mlflow.log_artifact(str(path), artifact_path=artifact_path)
        self._uploaded.add(key)

    def close(self, status='FINISHED'):
        mlflow.end_run(status=status)
