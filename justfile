set dotenv-load

_default:
    @just --list

build:
    uv build --clear --no-create-gitignore

install:
    uv tool install --editable --force .

publish: build
    UV_PUBLISH_TOKEN=$PYPI_REALBIKMAEV_TOKEN uv publish dist/*
