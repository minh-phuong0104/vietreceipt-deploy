import argparse
from pathlib import Path
import sys
from src.pipeline import Pipeline
from src.export import json_bytes, excel, preview


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    files = (
        [args.image]
        if args.image
        else sorted(
            p
            for p in args.input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
    )
    if not files:
        parser.error("Không tìm thấy ảnh.")
    pipeline = Pipeline(args.device)
    failed = False
    for file in files:
        try:
            data = file.read_bytes()
            result = pipeline.predict(data, file.name)
            folder = args.output_dir / file.name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_bytes(json_bytes(result))
            if "transform" in result:
                (folder / "regions.png").write_bytes(preview(data, result))
                (folder / "result.xlsx").write_bytes(excel(result))
            else:
                failed = True
            print(
                file.name,
                result["status"],
                len(result["items"]),
                "items",
                result["processing_time_ms"],
                "ms",
                folder,
                flush=True,
            )
            for issue in result["errors"]:
                print(issue, file=sys.stderr)
        except Exception as e:
            failed = True
            print(file, e, file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
