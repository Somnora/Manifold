"""The Intel Mac app has the OpenSSL that the other installers have (Phase 167).

They get it inside the published builds of `cryptography`. For Intel Macs there
are none any more, and scripts/build-openssl.sh names a version of its own."""

import platform
import re
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.backends.openssl import backend

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build-openssl.sh"


@pytest.mark.skipif(sys.platform == "darwin" and platform.machine() == "x86_64",
                    reason="there it is whatever cryptography was compiled with")
def test_the_intel_app_gets_the_openssl_of_the_others():
    version = re.search(r"^version=(\S+)$", SCRIPT.read_text(), re.M)[1]
    assert backend.openssl_version_text().split()[1] == version, (
        "change `version` and `sha256` in scripts/build-openssl.sh")
