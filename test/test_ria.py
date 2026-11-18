import subprocess


def test_ria_hello_prints_greeting() -> None:
    run = subprocess.run(["ria", "hello"], capture_output=True, text=True, check=True)
    assert run.stdout == "hello ria!\n"
