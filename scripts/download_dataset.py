"""Download and verify the dataset linked in README.md."""

import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile

URL = (
    "https://drive.google.com/file/d/1JtnKnuqdeWJf-VRtabzqvQp8wHh9bWPy/view?usp=sharing"
)
CSV_NAME = "TRIFOR_Bosch52_processed.csv"
CSV_SHA256 = "1bdd9ec702391e842beb46d7f6cec31b91e8f1611971d610be3e1cc0f1249491"
ZIP_SHA256 = "659443056f42653a74a93e8586c9898c4e1299c6c76f7aa52e44939e88e68214"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data") / CSV_NAME)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists():
        if sha(target) != CSV_SHA256:
            raise ValueError(f"Existing file has a different checksum: {target}")
        print(f"Dataset already verified: {target}")
        return
    import gdown

    target.parent.mkdir(parents=True, exist_ok=True)
    download = target.with_suffix(".download")
    file_id = URL.split("/d/", 1)[1].split("/", 1)[0]
    if gdown.download(id=file_id, output=str(download), quiet=False) is None:
        raise RuntimeError("Download failed; download the dataset from the README link")
    digest = sha(download)
    if digest == CSV_SHA256:
        download.replace(target)
    elif zipfile.is_zipfile(download):
        if digest != ZIP_SHA256:
            raise ValueError(
                "Downloaded ZIP checksum does not match the released dataset"
            )
        partial = target.with_suffix(".partial.csv")
        with zipfile.ZipFile(download) as archive:
            if archive.namelist() != [CSV_NAME]:
                raise ValueError("Unexpected ZIP contents")
            with archive.open(CSV_NAME) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
        if sha(partial) != CSV_SHA256:
            raise ValueError("Extracted CSV checksum mismatch")
        partial.replace(target)
        download.unlink()
    else:
        raise ValueError("Downloaded content does not match the released dataset")
    print(f"Dataset verified: {target}")


if __name__ == "__main__":
    main()
