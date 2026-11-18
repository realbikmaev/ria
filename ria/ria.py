from cyclopts import App

ria = App(name="ria")


def hello() -> str:
    return "hello ria!"


@ria.command(name="hello")
def cmd_hello() -> None:
    print(hello())
