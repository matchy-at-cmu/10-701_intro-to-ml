"""Download the pinned font files used when building the Shiroa book."""

import hashlib
import io
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


def download(url: str, digest: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256: {url}")
    return data


def main() -> None:
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    charter = download(
        "https://practicaltypography.com/fonts/Charter%20210112.zip",
        "b40297f1a615f94594bdad0995848eb2223fb53ccb4ea197cabf24439bd811c9",
    )
    with ZipFile(io.BytesIO(charter)) as archive:
        for name in archive.namelist():
            if name.endswith(".ttf") and "/Charter/" in name:
                (output / Path(name).name).write_bytes(archive.read(name))

    adobe = "https://raw.githubusercontent.com/adobe-fonts/source-han-serif/7889f11bf31170b5d092a083b357c8c8130f89e0/OTF/SimplifiedChinese"
    nerd = "https://raw.githubusercontent.com/ryanoasis/nerd-fonts/b894ea7803af6aade63d60a4381e006098ec9c4d/patched-fonts/IBMPlexMono"
    files = {
        "SourceHanSerifSC-Regular.otf": (
            adobe,
            "78aa7a328fd974df2d688c8a9fd74a33d8334dfa84ab24d9d11efb2ffc464117",
        ),
        "SourceHanSerifSC-Bold.otf": (
            adobe,
            "706b8c0de2deff6cbc0c87e2cdedfd33a78b7ffd76cebb4549012f197ba611fe",
        ),
        "BlexMonoNerdFontMono-Regular.ttf": (
            nerd,
            "9f8fe62fc71c7463677fb8dc6e47fe77aa470649383be0731706f746468b61eb",
        ),
        "BlexMonoNerdFontMono-Bold.ttf": (
            nerd,
            "0f0b5fc5970a8272bfa3a97e4aae465dd91b4da0faa76662635bc7bd1b91731d",
        ),
        "BlexMonoNerdFontMono-Italic.ttf": (
            nerd,
            "10de7ab123ded8e6e43cd4636e34fce6d6ac2c0a30a92af683b4567e9644cc15",
        ),
        "BlexMonoNerdFontMono-BoldItalic.ttf": (
            nerd,
            "b90e11a0b64899b32c250c4a58070ff07357e674f0a7c066b64038a4194d5c9c",
        ),
    }
    for name, (base, digest) in files.items():
        (output / name).write_bytes(download(f"{base}/{name}", digest))
        print(f"Downloaded {name}", flush=True)


if __name__ == "__main__":
    main()
