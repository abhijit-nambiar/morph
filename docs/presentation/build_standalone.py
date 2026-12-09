"""Bundle index.html + css/js/images into one self-contained morph-showcase.html."""

import base64
import mimetypes
import re
from pathlib import Path

HERE = Path(__file__).parent


def data_uri(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith(b"version https://git-lfs"):
        raise SystemExit(f"{path} is a Git LFS pointer; run `git lfs pull` first")
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def main() -> None:
    html = (HERE / "index.html").read_text(encoding="utf-8")
    html = re.sub(
        r'<link rel="stylesheet" href="([^"]+)" />',
        lambda m: f"<style>\n{(HERE / m.group(1)).read_text(encoding='utf-8')}\n</style>",
        html,
    )
    html = re.sub(
        r'<script src="([^"]+)"></script>',
        lambda m: "<script>\n" + (HERE / m.group(1)).read_text(encoding="utf-8").replace("</script", "<\\/script") + "\n</script>",
        html,
    )
    html = re.sub(r'(src|href)="(assets/[^"]+)"', lambda m: f'{m.group(1)}="{data_uri(HERE / m.group(2))}"', html)
    out = HERE / "morph-showcase.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
