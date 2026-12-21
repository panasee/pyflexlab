"""Python package for flexible laboratory data analysis and visualization."""

import os
from pyomnix.omnix_logger import get_logger
from pyflexlab.constants import set_envs, set_paths

if "PYLAB_LOCAL_SPECIFIC" in os.environ and "PYLAB_OUT_SPECIFIC" in os.environ:
    set_paths(local_db_path=os.getenv("PYLAB_LOCAL_SPECIFIC"), out_db_path=os.getenv("PYLAB_OUT_SPECIFIC"))
else:
    set_envs()
    set_paths()

from pyflexlab.file_organizer import FileOrganizer
from pyflexlab.measure_manager import MeasureManager
from pyflexlab.data_process import DataProcess
from pyflexlab.measure_flow import MeasureFlow
from pyflexlab.constants import DATE_FORMAT

logger = get_logger(__name__)

def initialize_with_templates():
    """
    This function will copy necessary files from the templates folder to the LOCAL_DB_PATH
    """
    import os
    import shutil
    from pathlib import Path
    from pyflexlab.constants import LOCAL_DB_PATH

    if LOCAL_DB_PATH is None:
        logger.warning("LOCAL_DB_PATH is not set. Cannot copy templates.")
        return

    local_db_dir = Path(LOCAL_DB_PATH)
    local_db_dir.mkdir(parents=True, exist_ok=True)

    templates_dir = Path(__file__).parent / "templates"

    for name in ("assist_measure.ipynb", "assist_post.ipynb", "measure_types.json"):
        target_path = local_db_dir / name
        if not target_path.exists():
            shutil.copy2(templates_dir / name, target_path)
            logger.info(f"Copied template: {name}")
        else:
            logger.warning(
                f"Skipped existing template: {name} already exists at {target_path}; not overwriting local file."
            )
