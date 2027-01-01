import os


def load_env_var(name: str) -> str:
    var = os.environ.get(name)
    if var is None or len(var) == 0:
        raise ValueError(f"Environment variable {name} not defined")
    return var
