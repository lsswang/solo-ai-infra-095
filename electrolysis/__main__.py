"""``python -m electrolysis`` runs the end-to-end verification gates."""

import sys

from .verify import main

if __name__ == "__main__":
    sys.exit(main())
