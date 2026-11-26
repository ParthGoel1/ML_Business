"""Download and retain original French Library archives and CSV bytes."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
ARCHIVES = [
    "49_Industry_Portfolios_CSV.zip",
    "49_Industry_Portfolios_daily_CSV.zip",
    "F-F_Research_Data_Factors_CSV.zip",
    "F-F_Research_Data_Factors_daily_CSV.zip",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_originals(archive):
    """Validate ZIP CRCs and refuse to overwrite a different existing raw CSV."""
    extracted = []
    with ZipFile(archive) as zipped:
        bad_member = zipped.testzip()
        if bad_member:
            raise ValueError(f"Corrupt ZIP member: {bad_member}")
        members = [m for m in zipped.infolist() if m.filename.lower().endswith(".csv")]
        if not members:
            raise ValueError(f"No CSV files in {archive.name}")
        for member in members:
            target = RAW / Path(member.filename).name
            original = zipped.read(member)
            if target.exists() and target.read_bytes() != original:
                raise ValueError(f"Existing raw file differs: {target}. Move it aside before retrying.")
            if not target.exists():
                target.write_bytes(original)
            extracted.append({"file": target.name, "sha256": sha256(target), "bytes": target.stat().st_size})
    return extracted


def download_one(session, name):
    archive = RAW / name
    url = BASE_URL + name
    if archive.exists():
        print(f"Using existing archive: {name}")
    else:
        temporary = archive.with_suffix(".zip.part")
        print(f"Downloading {url}")
        try:
            with session.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        output.write(chunk)
            # Do not retain an HTML error response as a successful ZIP download.
            with ZipFile(temporary) as zipped:
                if zipped.testzip() is not None:
                    raise ValueError("ZIP integrity check failed")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    csv_files = extract_originals(archive)
    return {"url": url, "archive": name, "sha256": sha256(archive), "csv_files": csv_files}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "download_manifest.json"
    prior = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    old_entries = {entry["archive"]: entry for entry in prior.get("datasets", [])}
    entries = []
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for name in ARCHIVES:
            try:
                entry = download_one(session, name)
            except (requests.RequestException, BadZipFile, ValueError, OSError) as error:
                raise SystemExit(f"Failed to acquire {name}: {error}. No substitute data were created.") from error
            old = old_entries.get(name, {})
            same_archive = old.get("sha256") == entry["sha256"]
            entry["first_recorded_utc"] = old.get("first_recorded_utc") if same_archive else datetime.now(timezone.utc).isoformat()
            entries.append(entry)
    manifest_path.write_text(json.dumps({"datasets": entries}, indent=2) + "\n")
    print(f"All {len(ARCHIVES)} original archives and their CSV files are available.")


if __name__ == "__main__":
    main()
