#!/usr/bin/env python3
"""Can a machine at Google still be started from our image, and get its driver?

Google's page of operating systems says until when it has an image. The driver
step of our boot script is run on that Ubuntu against today's package lists, for
the newest kernel that Google's images have, and apt says what it would install.
No key, no machine, nothing is installed. The second half needs Docker, or to be
run on Ubuntu itself.

    cd backend && uv run python ../scripts/check-google-machine.py
"""

import datetime
import html
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from app.cloud_init import build_user_data  # noqa: E402
from app.providers.gcp_provider import RealGCPProvider  # noqa: E402

PAGE = "https://docs.cloud.google.com/compute/docs/images/os-details"
DAYS = 120          # so long before the last image goes, there has to be a next one
AROUND = """
set -euo pipefail
command -v apt-cache >/dev/null || exit 9
command apt-get update -qq
NEWEST="$(apt-cache search --names-only '^linux-modules-nvidia-[0-9]+-server-[0-9.-]+-gcp$' \\
  | grep -oE '[0-9.]+-[0-9]+-gcp' | sort -V | tail -n 1)"
uname() { echo "$NEWEST"; }
modprobe() { :; }
again() { "$@"; }
apt-get() { case "$1" in update) ;; *) command apt-get -s "$@" >/dev/null;; esac; }
"""


def rows(page: str):
    for row in re.findall(r"<tr.*?</tr>", page, re.S):
        yield [" ".join(html.unescape(re.sub("<[^>]+>", " ", cell)).split())
               for cell in re.findall(r"<t[dh].*?</t[dh]>", row, re.S)]


def last_day(says: str) -> datetime.date | None:
    """"April 2027 (ESM April 2032)" is the first of April 2027."""
    found = re.match(r"([A-Z][a-z]+) (\d{4})", says)
    return found and datetime.datetime.strptime(" ".join(found.groups()), "%B %Y").date()


def the_images(page: str, today: datetime.date):
    left = []
    for image in RealGCPProvider.IMAGES:
        family = image.rsplit("/", 1)[1]
        row = next((r for r in rows(page) if len(r) > 5 and family in r[2].split()), None)
        day = row and last_day(row[5])
        if not row or row[4] != "GA" or not day:
            yield family, True, f"Google's page says {row}", None
            continue
        left.append((day - today).days)
        yield family, False, f"until {day:%B %Y}", re.search(r"-(\d\d)(\d\d)-", family).groups()
    if max(left, default=0) < DAYS:
        yield "a next image", True, f"the last of ours goes in {max(left, default=0)} days", None


def the_driver(ubuntu: str) -> tuple[str, str]:
    script = build_user_data()
    step = script[script.index("if ! command -v nvidia-smi"):script.index("# --- Docker")]
    step = step.replace("command -v nvidia-smi", "false")
    run = ["bash", "-s"] if not shutil.which("docker") else [
        "docker", "run", "--rm", "-i", "--platform", "linux/amd64", f"ubuntu:{ubuntu}", "bash", "-s"]
    said = subprocess.run(run, input=AROUND + step + 'echo "takes ${DRIVER:-none} for $KVER"\n',
                          capture_output=True, text=True, encoding="utf-8")
    if said.returncode == 9:
        return "SKIP", "there is neither Docker nor apt here"
    last = (said.stdout.strip().splitlines() or [""])[-1]
    if said.returncode or not re.match(r"takes \d", last):
        return "FAIL", said.stdout[-1500:] + said.stderr[-1500:]
    return "PASS", last


def main() -> int:
    request = urllib.request.Request(PAGE, headers={"User-Agent": "check-google-machine"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        page = answer.read().decode("utf-8")
    failed = 0
    for family, wrong, why, release in the_images(page, datetime.date.today()):
        print(f"{'FAIL' if wrong else 'PASS'}  {family}: {why}")
        failed += wrong
        if release:
            how, why = the_driver(".".join(release))
            print(f"{how}  its driver: {why}")
            failed += how == "FAIL"
    print(f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
