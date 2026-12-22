"""Optional MeasureFlow runner for an independent Agent process."""
import json
from pathlib import Path
from uuid import uuid4

from pyflexlab_ai import RequestError
from ..file_organizer import FileOrganizer
from ..measure_flow import MeasureFlow


class AgentFlow(MeasureFlow):
    """Run ordinary Recipes without registering a project or reopening existing files.

    A Recipe is Python code. Only operations sent through the Host client
    receive the Host's automatic checks and device ownership coordination.
    """

    _record_only = True

    def __init__(self, client):
        caps = client.capabilities()
        if not caps.ok:
            raise RequestError(caps)
        member = next(iter(caps.instruments.values())) if "instruments" in caps else caps
        project = Path(member["limits"]["project"]).resolve(strict=True)
        self.proj_name = project.name
        self._out_database_dir_proj = project / "AI" / "recipes" / uuid4().hex
        # MeasurementRecipe uses the standard filename schema. Independent
        # Kernels can run with the packaged schema without a local database.
        if FileOrganizer.measure_types_json is None:
            root = FileOrganizer._local_database_dir
            if root is None:
                root = Path(__file__).parents[1] / "templates"
            with (root / "measure_types.json").open(encoding="utf-8") as stream:
                FileOrganizer.measure_types_json = json.load(stream)
        self._init_measurement(connect_visa=False)
