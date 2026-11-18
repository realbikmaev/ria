from cyclopts import App

from ria import hello

ria = App(name="ria")


@ria.command(name="hello")
def print_hello() -> None:
    print(hello())
