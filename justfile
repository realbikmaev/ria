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

install:
    uv tool install --editable --force .

publish: build
    UV_PUBLISH_TOKEN=$PYPI_REALBIKMAEV_TOKEN uv publish dist/*
