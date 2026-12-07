import sys

import _quail_native


def main() -> None:
    try:
        _quail_native.serve(sys.argv[1:])
    except ValueError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
