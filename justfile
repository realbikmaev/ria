_default:
    @just --list

lint:
    ruff format ria test tool
    ruff check --fix ria test tool
    uv run slopless
    uv run python tool/lint.py
    ty check --error-on-warning ria test tool
    basedpyright ria test tool
    uv run pytest -q

bump-agents *args:
    uv run python tool/bump_agents.py {{args}}

e2e:
    uv run pytest -m docker -v

build:
    uv build --clear --no-create-gitignore
    @uv run python -c 'import pathlib, re, tarfile, zipfile; z = zipfile.ZipFile(next(pathlib.Path("dist").glob("*.whl"))); ok_pkg = {"ria/py.typed", "ria/runtime_pyproject.toml", "ria/runtime_uv.lock"}; bad_w = [n for n in z.namelist() if not (n.endswith("/") or re.fullmatch(r"ria-[^/]+\.dist-info/[^/]+", n) or (n.startswith("ria/") and n.endswith(".py")) or n in ok_pkg)]; assert not bad_w, f"unexpected wheel entries: {bad_w}"; t = tarfile.open(next(pathlib.Path("dist").glob("*.tar.gz"))); ok_root = {"PKG-INFO", "pyproject.toml", "pyproject.toml.orig", "README.md"}; bad_s = [m.name for m in t.getmembers() if not m.isdir() and (rel := m.name.split("/", 1)[1] if "/" in m.name else "") not in ok_root and rel not in ok_pkg and not (rel.startswith("ria/") and rel.endswith(".py"))]; assert not bad_s, f"unexpected sdist entries: {bad_s}"'

install:
    uv tool install --editable --force .

publish: build
    UV_PUBLISH_TOKEN=$PYPI_REALBIKMAEV_TOKEN uv publish dist/*
