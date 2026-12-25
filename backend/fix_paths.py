import json
from pathlib import Path

base = Path("models/kie/header/kie/models/header-v10-legal-20261205-r3")
for entry in json.loads((base / "training.json").read_text("utf8"))[
    "field_line_models"
].values():
    name = entry["folder"]
    target = Path(name.replace(chr(92), "/"))
    assert (
        target.parent == Path("line-fields")
        and (base / target / "training.json").is_file()
    )
    if str(target) != name:
        (base / name).symlink_to(target, target_is_directory=True)
