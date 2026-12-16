import os
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import mlflow
from .store import directory


def configure(root=None, experiment="gate0"):
    root = directory() if root is None else root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + str(root / "mlflow.sqlite")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment(experiment)


def registry():
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    from sklearn import __version__ as sklearn_version

    configure()
    data = pd.DataFrame(np.random.default_rng(17).normal(size=(64, 2)), columns=["x", "y"])
    params = dict(n_estimators=16, random_state=17, n_jobs=1)
    detector = IsolationForest(**params).fit(data)
    original = detector.predict(data)
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics({"rows": len(data), "flagged": int((original == -1).sum())})
        info = mlflow.sklearn.log_model(detector, name="forest", registered_model_name="gate0-forest",
                                       input_example=data.head(2), pip_requirements=[f"scikit-learn=={sklearn_version}"])
        uri = f"models:/gate0-forest/{info.registered_model_version}"
        predictions = mlflow.sklearn.load_model(uri).predict(data)
        np.testing.assert_array_equal(original, predictions)
        return {"run": run.info.run_id, "uri": uri, "identical_predictions": len(data)}
