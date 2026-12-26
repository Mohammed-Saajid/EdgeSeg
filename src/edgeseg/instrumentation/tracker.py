import math
import mlflow

class Tracker:
    def __init__(self, experiment: str, config: dict):
        mlflow.set_experiment(experiment)
        self.run = mlflow.start_run()
        mlflow.log_params({k: str(v) for k,v in config.items()})

    def metrics(self, values, step):
        mlflow.log_metrics({k: float(v) for k,v in values.items() if math.isfinite(float(v))}, step=step)

    def artifact(self, path):
        mlflow.log_artifact(str(path))

    def close(self, status='FINISHED'):
        mlflow.end_run(status=status)
