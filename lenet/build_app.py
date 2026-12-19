#!/usr/bin/env python3
"""Bundle template.html, style.css, app.js, and trained weights JSON into a single standalone HTML file."""
import os
import shutil

ROOT = "/home/disk/disk1/panzs/research/edu/lenet_lab"
SRC = os.path.join(ROOT, "src")

def build():
    with open(os.path.join(SRC, "template.html"), "r", encoding="utf-8") as f:
        tpl = f.read()
    with open(os.path.join(SRC, "style.css"), "r", encoding="utf-8") as f:
        css = f.read()
    with open(os.path.join(SRC, "app.js"), "r", encoding="utf-8") as f:
        js = f.read()
    with open(os.path.join(ROOT, "lenet_weights_and_samples.json"), "r", encoding="utf-8") as f:
        model_json = f.read()

    # Prevent accidental </script> termination if any string contained it
    model_json_safe = model_json.replace("</script>", "<\\/script>")

    out = tpl.replace("/*__CSS__*/", css)
    out = out.replace("/*__MODEL_DATA__*/", model_json_safe)
    out = out.replace("/*__APP_JS__*/", js)

    out_lab = os.path.join(ROOT, "lenet_lab.html")
    out_idx = os.path.join(ROOT, "index.html")
    with open(out_lab, "w", encoding="utf-8") as f:
        f.write(out)
    shutil.copyfile(out_lab, out_idx)

    size_kb = os.path.getsize(out_lab) / 1024.0
    print(f"Built standalone HTML: {out_lab} ({size_kb:.1f} KB)")
    print(f"Copied GitHub Pages entry: {out_idx} ({size_kb:.1f} KB)")

if __name__ == "__main__":
    build()
