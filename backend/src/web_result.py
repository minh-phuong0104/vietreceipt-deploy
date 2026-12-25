import base64

from .export import excel


def response(result):
    # Do not forward local paths, model traces or raw exceptions.
    result.pop("debug", None)
    result["missing_resources"] = {
        key: "Chưa cài" for key in result.get("missing_resources", {})
    }
    result["errors"] = [
        {"module": e["module"], "message": "Lỗi xử lý"} for e in result["errors"]
    ]
    return {"receipt": result, "xlsx": base64.b64encode(excel(result)).decode("ascii")}
