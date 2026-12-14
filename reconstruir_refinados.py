import json
import sys
from pathlib import Path


def main(raw_dir, filenames_dir, out_dir):
    raw_dir, filenames_dir, out_dir = Path(raw_dir), Path(filenames_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = {p.stem: json.load(open(p)) for p in raw_dir.glob("*.json")}
    missing = 0
    for fn_path in sorted(filenames_dir.glob("*.json")):
        video = fn_path.stem
        if video not in raw:
            continue
        fn = json.load(open(fn_path))
        out = {}
        for frame, neigh in fn.items():
            row = {}
            for k, ref in neigh.items():
                v, f = ref.rsplit("/", 1)
                if v in raw and f in raw[v]:
                    row[k] = raw[v][f]
                else:
                    missing += 1
                    row[k] = None
            out[frame] = row
        json.dump(out, open(out_dir / f"{video}.json", "w"), indent=4)
    print("videos escritos:", len(list(out_dir.glob("*.json"))))
    print("vecinos sin puntaje:", missing, "(debe ser 0)")


main(sys.argv[1], sys.argv[2], sys.argv[3])
