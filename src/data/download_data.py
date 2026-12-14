"""Download the raw Wyscout and Transfermarkt data into data/raw/.

Run from anywhere inside the repo (Windows, macOS, or Linux):

    python src/data/download_data.py           # fetch whatever is missing
    python src/data/download_data.py --force   # re-download everything

or from a notebook or Python code:

    from src.data.download_data import download_all
    download_all()                              # same as the first command; raises DownloadError on failure
    download_all(quiet=True)                    # only print downloads, failures and the final line

Uses only the Python standard library. Files that already exist are skipped,
and downloads are written to a temporary ``.part`` file first so an interrupted
run never leaves a truncated file that looks complete.

Notes on the sources:
- Wyscout (figshare) is a fixed 2017/18 release, so it is reproducible.
- Transfermarkt (dcaribou/transfermarkt-datasets) URLs always serve the latest
  snapshot. To keep everyone on identical data we pin the snapshot published
  2026-09-05 (data current to 2026-07-06) by MD5 in ``TM_MD5``. Downloads and
  existing files are checked against it, so if upstream ever changes a file
  the script fails loudly instead of silently handing out different data.
- ClubElo ratings come from the xgabora/Club-Football-Match-Data GitHub mirror
  (the ClubElo API was down). The URL is pinned to a commit and checked by MD5.
  Snapshots are on the 1st and 15th of each month; records up to 2025-06-01
  are genuine ClubElo ratings.
- Understat player-season stats and shots (big 5, 2014/15-2020/21) come from
  the douglasbc/scraping-understat-dataset GitHub repo, pinned to its final
  commit. A commit-pinned URL always serves identical content, so no per-file
  MD5 is stored. 2021/22 is left out because that repo stopped mid-season.
  Understat asks not to be crawled and the repo has no licence: we only
  download the published copy, never redistribute it, and credit the source
  (see Plan.md, decision on Understat permission).
- EA Sports FC player ratings (Kaggle stefanoleone992/ea-sports-fc-24-complete-player-dataset,
  CC0) are a milestone 2 source (Plan.md, M2.8) and are fetched separately, because Kaggle needs an
  API token:

      python src/data/download_data.py --eafc     # also fetch EA FC
      from src.data.download_data import download_eafc; download_eafc()

  EA FC is pinned by MD5 to Kaggle version 4 (``male_players.csv.zip``, 96,336,675 bytes unzipped)
  and downloaded with the Kaggle CLI, which reads the token from ``~/.kaggle/`` (never put it in
  the repo). Without a token, download ``male_players.csv`` by hand from
  https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset and put
  the unzipped file in data/raw/eafc/; its size (96,336,675 bytes = version 4) is checked instead
  of the zip's MD5. (The Reep register was considered for EA <-> Transfermarkt matching, but its
  ``key_sofifa`` column isn't the SoFIFA id, so it isn't downloaded; D26.)
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

LEAGUES = ["England", "France", "Germany", "Italy", "Spain"]

FIGSHARE = "https://ndownloader.figshare.com/files"
WYSCOUT_FILES = {"players.json": f"{FIGSHARE}/15073721", "teams.json": f"{FIGSHARE}/15073697"}
WYSCOUT_ZIPS = {  # zip URL -> member file prefix; only the five league files are extracted
    f"{FIGSHARE}/14464622": "matches",
    f"{FIGSHARE}/14464685": "events",
}

TM_BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TM_TABLES = ["players", "transfers", "appearances", "games", "clubs", "player_valuations"]
TM_MD5 = {  # pinned snapshot: published 2026-09-05, data current to 2026-07-06
    "players": "bf46ce79e2aec6db1decce7713bb618c",
    "transfers": "21cdd99be19205ed521890c45da44235",
    "appearances": "2b39bcd2f5116aa020cdf69cbb8fe3d6",
    "games": "9d56854283f5d47601688ffbd3baaedd",
    "clubs": "f30713f2d0022ca4ecbb382cd695e389",
    "player_valuations": "087cb1d21a2469ff4a597b6ca86cced4",
}

ELO_URL = ("https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data/"
           "2e8632bc31753bc241171b007683ec36085f6382/data/EloRatings.csv")
ELO_MD5 = "5e34acea35f33b1a96a494c9cd450ae9"

KAGGLE_EAFC = "stefanoleone992/ea-sports-fc-24-complete-player-dataset"
EAFC_ZIP, EAFC_MD5 = "male_players.csv.zip", "f6a8e4e2a22f638a1ff807db1003b4c2"   # Kaggle version 4
EAFC_CSV_BYTES = 96_336_675

UNDERSTAT_BASE = ("https://raw.githubusercontent.com/douglasbc/scraping-understat-dataset/"
                  "87960c218d873b63daabdd851e93adbecab77faa/datasets")
UNDERSTAT_LEAGUES = ["epl", "la_liga", "bundesliga", "serie_a", "ligue_1"]
UNDERSTAT_SEASONS = [f"{y % 100:02d}-{(y + 1) % 100:02d}" for y in range(2014, 2021)]  # 14-15 ... 20-21
UNDERSTAT_FILES = [f"{kind}_{lg}_{s}.csv" for lg in UNDERSTAT_LEAGUES for s in UNDERSTAT_SEASONS
                   for kind in ("players", "shots")]


def find_repo_root() -> Path:
    """Walk up from this file to the folder that contains data/raw."""
    for p in Path(__file__).resolve().parents:
        if (p / "data" / "raw").is_dir():
            return p
    sys.exit("Could not find data/raw above this script; run it from inside the repo.")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, md5: str | None = None) -> None:
    """Stream url to dest via a .part file, printing progress.

    If md5 is given, the file is only moved into place when its hash matches.
    """
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    h = hashlib.md5()
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print(f"\r  {dest.name}: {done / 1e6:.1f} MB" + " " * 20)
    if md5 and h.hexdigest() != md5:
        tmp.unlink()
        raise ValueError("does not match the pinned snapshot (upstream changed the file); "
                         "ask the team before updating the pinned MD5")
    tmp.replace(dest)


def fetch(url: str, dest: Path, force: bool, failures: list[str], md5: str | None = None,
          quiet: bool = False) -> None:
    if dest.exists() and not force:
        if md5 and file_md5(dest) != md5:
            print(f"  FAILED {dest.name}: your copy differs from the pinned snapshot; "
                  "re-run with --force to replace it")
            failures.append(dest.name)
        elif not quiet:
            print(f"  {dest.name}: already present" + (", checksum OK" if md5 else "") + ", skipping")
        return
    try:
        download(url, dest, md5)
    except Exception as exc:  # keep going so one bad link doesn't block the rest
        print(f"\n  FAILED {dest.name}: {exc}")
        failures.append(dest.name)


def fetch_league_zip(url: str, prefix: str, out_dir: Path, force: bool, failures: list[str],
                     quiet: bool = False) -> None:
    """Download a Wyscout zip and extract only the five league files."""
    wanted = [f"{prefix}_{lg}.json" for lg in LEAGUES]
    if all((out_dir / w).exists() for w in wanted) and not force:
        if not quiet:
            print(f"  {prefix}_*.json: already present, skipping")
        return
    zip_path = out_dir / f"{prefix}.zip"
    try:
        download(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            members = {Path(n).name: n for n in zf.namelist()}
            for w in wanted:
                if w not in members:
                    raise FileNotFoundError(f"{w} missing from {zip_path.name}")
                with zf.open(members[w]) as src, open(out_dir / w, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"  extracted {w}")
    except Exception as exc:
        print(f"\n  FAILED {prefix}.zip: {exc}")
        failures.append(f"{prefix}.zip")
    finally:
        zip_path.unlink(missing_ok=True)


class DownloadError(RuntimeError):
    """Raised when some files could not be downloaded or failed their checksum."""


def download_all(force: bool = False, quiet: bool = False) -> Path:
    """Download every source into data/raw/ and return that folder.

    Files already present are skipped (Transfermarkt and ClubElo are re-checked against their
    MD5), so this is cheap to call at the top of every notebook. Raises DownloadError listing the
    failed or missing files; files that did download are kept, so calling it again retries only
    what's missing.

    quiet=True hides the section headers and the "already present" lines, so when everything is
    there it prints a single line. Downloads, failures and the final line are always printed.
    """
    raw = find_repo_root() / "data" / "raw"
    wy_dir, tm_dir, elo_dir = raw / "wyscout", raw / "transfermarkt", raw / "clubelo"
    us_dir = raw / "understat"
    for d in (wy_dir, tm_dir, elo_dir, us_dir):
        d.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    def header(text: str) -> None:
        if not quiet:
            print(text)

    header(f"Wyscout -> {wy_dir}")
    for name, url in WYSCOUT_FILES.items():
        fetch(url, wy_dir / name, force, failures, quiet=quiet)
    for url, prefix in WYSCOUT_ZIPS.items():
        fetch_league_zip(url, prefix, wy_dir, force, failures, quiet=quiet)

    header(f"Transfermarkt -> {tm_dir}")
    for t in TM_TABLES:
        fetch(f"{TM_BASE}/{t}.csv.gz", tm_dir / f"{t}.csv.gz", force, failures, TM_MD5[t], quiet=quiet)

    header(f"ClubElo -> {elo_dir}")
    fetch(ELO_URL, elo_dir / "EloRatings.csv", force, failures, ELO_MD5, quiet=quiet)

    header(f"Understat -> {us_dir}")
    for name in UNDERSTAT_FILES:
        league = name.split("_", 1)[1].rsplit("_", 1)[0]  # players_la_liga_17-18.csv -> la_liga
        fetch(f"{UNDERSTAT_BASE}/{league}/{name}", us_dir / name, force, failures, quiet=quiet)

    expected = ([wy_dir / n for n in WYSCOUT_FILES]
                + [wy_dir / f"{p}_{lg}.json" for p in WYSCOUT_ZIPS.values() for lg in LEAGUES]
                + [tm_dir / f"{t}.csv.gz" for t in TM_TABLES]
                + [elo_dir / "EloRatings.csv"]
                + [us_dir / n for n in UNDERSTAT_FILES])
    missing = [p.name for p in expected if not p.exists()]
    if failures or missing:
        raise DownloadError(f"Incomplete. Failed: {', '.join(failures) or '-'} | "
                            f"Missing: {', '.join(missing) or '-'}. "
                            "Run again to retry; files already downloaded are kept. A file whose "
                            "checksum fails is only replaced with force=True (--force).")
    print(("" if quiet else "\n") + f"Done: all {len(expected)} files are in {raw}")
    return raw


def download_eafc(force: bool = False, quiet: bool = False) -> Path:
    """Fetch the EA FC ratings (Kaggle, needs a token in ~/.kaggle/) into data/raw/eafc/.
    Returns data/raw. Raises DownloadError on failure."""
    import subprocess

    raw = find_repo_root() / "data" / "raw"
    ea_dir = raw / "eafc"
    ea_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    zip_path, csv_path = ea_dir / EAFC_ZIP, ea_dir / "male_players.csv"
    if csv_path.exists() and not force:
        ok = csv_path.stat().st_size == EAFC_CSV_BYTES
        print(f"  {csv_path.name}: present (unzipped), size {'OK' if ok else 'WRONG'}") if (not quiet or not ok) else None
        failures += [] if ok else [csv_path.name]
    elif zip_path.exists() and not force:
        ok = file_md5(zip_path) == EAFC_MD5
        print(f"  {EAFC_ZIP}: already present, checksum {'OK' if ok else 'FAILED'}") if (not quiet or not ok) else None
        failures += [] if ok else [EAFC_ZIP]
    else:
        kaggle = shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle"))
        print(f"  {EAFC_ZIP}: downloading from Kaggle ({KAGGLE_EAFC}) ...")
        res = subprocess.run([kaggle, "datasets", "download", KAGGLE_EAFC, "-f", "male_players.csv",
                              "-p", str(ea_dir), "-q", "--force"], capture_output=True, text=True)
        if res.returncode != 0 or not zip_path.exists():
            print(f"  FAILED: {res.stderr.strip()[:300]}  (Kaggle token in ~/.kaggle/? See the module docstring.)")
            failures.append(EAFC_ZIP)
        elif file_md5(zip_path) != EAFC_MD5:
            print(f"  FAILED: {EAFC_ZIP} checksum differs from Kaggle version 4; ask the team before updating it")
            failures.append(EAFC_ZIP)
    if failures:
        raise DownloadError(f"EA FC incomplete. Failed: {', '.join(failures)}")
    print(f"Done: EA FC is in {ea_dir}")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    parser.add_argument("--eafc", action="store_true", help="also fetch EA FC (needs a Kaggle token)")
    args = parser.parse_args()
    try:
        download_all(force=args.force)
        if args.eafc:
            download_eafc(force=args.force)
    except DownloadError as exc:
        print(f"\n{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
