"""Build labels.json from DAMO's own files instead of retyping them.

    python webapp/make_labels.py        # rewrites webapp/labels.json

test_server.py checks that labels.json still matches DAMO's scripts.
"""
import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def datafolder_attrs(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "DataFolder":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    t = sub.targets[0]
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        try:
                            out[t.attr] = ast.literal_eval(sub.value)
                        except Exception:
                            pass
    return out


def build(repo):
    demo = datafolder_attrs(repo / "RADAR_inference" / "inference_demo.py")
    merlin = datafolder_attrs(repo / "RADAR_inference" / "inference_merlin_testset.py")
    src = (repo / "RADAR_inference" / "inference_demo.py").read_text(encoding="utf-8")
    block = src[src.index("# organ_dict = {"): src.index("# }", src.index("# organ_dict = {"))]
    organ_en = dict(re.findall(r'"([^"]+)":\s*"([^"]+)"', block))

    organs = demo["organs"]
    assert len(organs) == 36 and all(o in organ_en for o in organs), "organ list mismatch"
    assert len(demo["test_items"]) == 146 and set(demo["test_items"]) == set(demo["english_mapping"])
    assert merlin["organs"] == organs
    assert set(merlin["test_items"]) == set(merlin["map_radar_merlin"])

    doc = (repo / "docs" / "INFERENCE.md").read_text(encoding="utf-8")
    auc = {m.group(1): float(m.group(2)) for m in re.finditer(r"^([a-z_]+) (0\.\d+)$", doc, re.M)}
    assert len(auc) == 21, auc

    def pretty(s):
        s = s.replace("_", " ")
        return s[:1].upper() + s[1:]

    labels = {
        "source": "Extracted from alibaba-damo-academy/damo-radar: RADAR_inference/inference_demo.py, inference_merlin_testset.py and docs/INFERENCE.md (AUCs on the Merlin test set)",
        "organs": [{"key": o, "label": organ_en[o][:1].upper() + organ_en[o][1:]} for o in organs],
        "radct": [
            {"key": k, "organ": k.split("_")[0], "label": demo["english_mapping"][k].split("_", 1)[1], "english": demo["english_mapping"][k]}
            for k in demo["test_items"]
        ],
        "merlin": [
            {"key": k, "organ": k.split("_")[0], "label": pretty(merlin["map_radar_merlin"][k]), "merlin_name": merlin["map_radar_merlin"][k], "damo_auc": auc[merlin["map_radar_merlin"][k]]}
            for k in merlin["test_items"]
        ],
    }
    return labels


def main():
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
    labels = build(repo)
    (HERE / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(labels['organs'])} organs, {len(labels['radct'])} RAD-CT findings, {len(labels['merlin'])} Merlin findings")


if __name__ == "__main__":
    main()
