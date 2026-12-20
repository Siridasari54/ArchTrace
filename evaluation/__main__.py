"""Allow `python -m evaluation` to run the evaluation CLI."""

from evaluation.runner import main

raise SystemExit(main())
