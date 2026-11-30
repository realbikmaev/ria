_default:
    @just --list

tidy:
    ruff format ria test
    ruff check --fix ria test
    ty check ria test
    basedpyright ria test
    uv run pytest -q

build:
    uv build --clear --no-create-gitignore

install:
    uv tool install --editable --force .

publish: build
    UV_PUBLISH_TOKEN=$PYPI_REALBIKMAEV_TOKEN uv publish dist/*
