from json import dumps
import os


def output_json(json_list, output_path):
    output = dumps(json_list, ensure_ascii=False, indent=2)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output)
