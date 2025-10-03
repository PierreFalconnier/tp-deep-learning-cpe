# TP DEEP LEARNING



Create a virtual environment. I recommand the python package manager **[uv](https://github.com/astral-sh/uv)** but your are free to use whatever you want and create your envirnment with `conda` for instance.

The depedencies are listed in the file `./pyproject.toml`.

If you use `uv`, create the environment :

```bash
uv venv
```

Then activate it:
```bash
source .venv/bin/activate
```

All dependencies are listed in pyproject.toml and pinned in uv.lock. To install them:
```bash
uv sync
```