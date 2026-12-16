_default:
    @just --list

tidy:
    ruff format ria test tools
    ruff check --fix ria test tools
    uv run python -m ria.slop
    ty check --error-on-warning ria test tools
    basedpyright ria test tools
    if [ -d ~/slopless ]; then uv run --with ~/slopless slopless; fi
    uv run pytest -q

bump-agents *args:
    uv run python tools/bump_agents.py {{args}}

e2e:
    uv run pytest -m docker -v

build:
    uv build --clear --no-create-gitignore

install:
    uv tool install --editable --force .

publish: build
    UV_PUBLISH_TOKEN=$PYPI_REALBIKMAEV_TOKEN uv publish dist/*
