import sys
from pathlib import Path

USER_DATA_DIR_FLAG = '--user-data-dir'
PORTABLE_FLAG = '--portable'
USER_DATA_DIR_NAME = 'user_data'


def resolve_user_data_dir():
    """
    Resolve the user_data directory path. Order of precedence:
    1. --user-data-dir CLI flag (pre-parsed from sys.argv before argparse)
    2. --portable + ../app exists: ../../user_data (electron build, where
       the project lives one level deeper than in classic portable mode)
    3. --portable: ../user_data
    4. Default: 'user_data'
    """
    explicit_dir = _user_data_dir_from_args(sys.argv)
    if explicit_dir is not None:
        return explicit_dir

    if PORTABLE_FLAG in sys.argv:
        script_dir = Path(__file__).resolve().parent.parent
        portable_dir = _first_existing(_portable_candidates(script_dir))
        if portable_dir is not None:
            return portable_dir

    return Path(USER_DATA_DIR_NAME)


def _user_data_dir_from_args(argv):
    """Read --user-data-dir before argparse runs."""
    for i, arg in enumerate(argv):
        if arg == USER_DATA_DIR_FLAG and i + 1 < len(argv):
            return Path(argv[i + 1])
        if arg.startswith(USER_DATA_DIR_FLAG + '='):
            return Path(arg.split('=', 1)[1])

    return None


def _portable_candidates(script_dir):
    # Electron build: ../app exists alongside the project; prefer ../../user_data.
    if (script_dir.parent / 'app').exists():
        yield script_dir.parent.parent / USER_DATA_DIR_NAME

    # Classic portable build: ../user_data.
    yield script_dir.parent / USER_DATA_DIR_NAME


def _first_existing(candidates):
    for path in candidates:
        if path.exists():
            return path

    return None
