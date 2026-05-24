"""Print the recommended commands to enable Arabic lexical resources."""

from __future__ import annotations


def main() -> None:
    print("pip install wn")
    print("python -m wn download omw-arb:2.0")
    print("Optional for morphology if your environment has build tools and a compatible Python:")
    print("pip install camel-tools")


if __name__ == "__main__":
    main()
