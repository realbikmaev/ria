from cyclopts import App

from ria import hello

ria = App(name="ria")


@ria.command(name="hello")
def cmd_hello() -> None:
    print(hello())
