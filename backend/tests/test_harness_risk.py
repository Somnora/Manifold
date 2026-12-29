"""Tests for app/harness/risk.py, the pure shell-command risk classifier.

The bypass table is the important one: every command in it was shown by a
reviewer (DESIGN section 9 and critique-1/2) to run code, write files or read
secrets while looking harmless. None of them may ever be read_only.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from app.harness import risk
from app.harness.risk import RISKS, Risk, classify, max_level

# ---------------------------------------------------------------------------
# 1. Reviewer bypasses: never read_only (DESIGN 9, the required list)
# ---------------------------------------------------------------------------

REVIEWER_BYPASSES = [
    "rg --pre sh x f",
    "env sh -c 'x'",
    "env FOO=1 ls",
    "FOO=1 ls",
    """awk 'BEGIN{print "id"|"sh"}'""",
    "find . -execdir rm {} +",
    "find . -fprint out",
    "find -L . -name x",
    "sort -o out in",
    "uniq in out",
    "tree -o out",
    "sed -n 'w out' f",
    "git status",
    "git -c core.fsmonitor=x status",
    "git log --output=f",
    "GIT_CONFIG_COUNT=1 git status",
    "cat <(id)",
    "echo hi > f",
    "echo hi >| f",
    "tail -f log",
    "grep -R x .",
    "grep -f pats f",
    "nvidia-smi -f out",
    "xargs rm < list",
    "timeout 5 rm -rf x",
    "less f",
    "python -c 'print(1)'",
    "jq -f prog f",
]


@pytest.mark.parametrize("command", REVIEWER_BYPASSES)
def test_reviewer_bypasses_are_never_read_only(command):
    result = classify(command)
    assert result.level != "read_only", (command, result)
    # Not read_only and not on the build/test allowlist means at least mutating.
    assert RISKS.index(result.level) >= RISKS.index("mutating"), (command, result)
    assert result.reasons


# More ways to run code, write files or read secrets that must not pass.
MORE_NOT_READ_ONLY = [
    "rg --pre=sh x f",
    "rg --pre-glob '*' x",
    "rg -L foo",
    "rg --follow foo",
    "rg -z foo",
    "rg --search-zip foo",
    "rg --hidden token",  # reads .git/config (probed); dropped from the allowlist
    "rg -u token",
    "rg -uu token",
    "printf *",
    "grep --dereference-recursive x .",
    "tail -F log",
    "tail --follow log",
    "find . -follow -name x",
    "find . -fls out",
    "find . -fprint0 out",
    "find . -printf '%p'",
    "find . -ok rm {} ;",
    "find -H . -name x",
    "sort --output=out in",
    "sort --compress-program=sh in",
    "tree -l",
    "nvidia-smi --filename=out",
    "nvidia-smi -r",
    "nvidia-smi -pm 1",
    "jq --rawfile a f .",
    "jq --slurpfile a f .",
    "jq -L dir .",
    "jq 'import \"x\" as $y; .' f",
    "jq 'env' f",
    "jq '$ENV.HOME' f",
    "env",  # prints the environment (see DECISIONS: deviation from DESIGN 9)
    "printenv",
    "printenv HOME",
    "diff -u a b",  # diff follows symlinks into directories (probed); not read_only
    "diff -r a b",
    "date -s 2020-01-01",
    "date 0101000020",
    "cd",
    "cd -",
    "cd -P ..",
    "printf -v x y",
    "echo $HOME",
    "echo ${HOME}",
    'echo "$HOME"',
    "echo $(id)",
    'echo "$(id)"',
    "echo `id`",
    "echo $'\\x41'",
    "cat {a,../.env}",
    "ls {a,b}",
    "cat *.txt",
    "ls *",
    "grep foo *.py",
    "grep foo* f",
    "rg foo -g *.py",
    "grep -r foo --include *.py .",
    "find . -name *.py",
    "uniq a*",
    "cat <> f",
    "cat << EOF\nhi\nEOF",
    "(ls)",
    "{ ls; }",
    "if true; then ls; fi",
    "for f in a; do cat $f; done",
    "! ls",
    "ls >/dev/stdout",
    "ls >& out",
    "/bin/ls",
    "./ls",
    "$CMD -la",
    "l$X",
    "command ls",
    "time ls",
    "nohup ls",
    "watch ls",
    "builtin cd x",
    "exec ls",
    "eval ls",
    "source x.sh",
    ". ./x.sh",
    "bash -c 'ls'",
    "sh x.sh",
    "zsh -c ls",
    "perl -e 'print 1'",
    "node -e '1'",
    "ruby -e '1'",
    "more f",
    "man ls",
    "vim f",
    "nano f",
    "head -c 10 f > out",
    "cat f >> out",
    "ls &> out",
    "test -n x",
    "[ -f x",
    "[[ -f x ]]",
    "pwd -P",
    "uname -n",
    "id -u",
    "which -a ls",
    "ls --color=always",
    "ls --color",
    "wc -L f",
    "stat -f %z f",
    "file -z f",
    "du -L .",
    "cmp -l a b",
    "tr a-z A-Z f g",
    "echo 'unterminated",
    'echo "unterminated',
    "",
    "   ",
    "ls\x00",
]


@pytest.mark.parametrize("command", MORE_NOT_READ_ONLY)
def test_more_commands_are_not_read_only(command):
    result = classify(command)
    assert result.level != "read_only", (command, result)


# ---------------------------------------------------------------------------
# 2. Positive read_only cases, with the paths the I/O side must jail
# ---------------------------------------------------------------------------

READ_ONLY_CASES = [
    # (command, expected path_operands)
    ("ls -la", []),
    ("ls", []),
    ("ls -l --color=never src", ["src"]),
    ("cat a.txt", ["a.txt"]),
    ('cat "my file.txt"', ["my file.txt"]),
    ("cat a b a", ["a", "b"]),
    ("grep -rn foo src", ["src"]),
    ("grep -rnE 'a|b' src lib", ["src", "lib"]),
    ("grep -e foo -e bar src", ["src"]),
    ("grep -c '' f", ["f"]),
    ("grep -r foo --include=*.py .", ["."]),
    ("grep --color=never -A3 -m 1 foo f", ["f"]),
    ("rg -n foo", []),
    ("rg -n foo src", ["src"]),
    ("rg -g '*.py' -t py foo", []),
    ("rg --files src", ["src"]),
    ("rg --color never --no-heading -S foo", []),
    ("find . -name '*.py' -type f", ["."]),
    ("find src tests -maxdepth 2 -type d", ["src", "tests"]),
    ("find . -newer setup.py -print", [".", "setup.py"]),
    ("find . \\( -name a -o -iname b \\) -print0", ["."]),
    ("find . -size +1M -mtime -2", ["."]),
    ("head -n 50 f", ["f"]),
    ("head -50 f", ["f"]),
    ("head -n50 f", ["f"]),
    ("tail -n +5 f", ["f"]),
    ("wc -l f", ["f"]),
    ("wc -lw a b", ["a", "b"]),
    ("du -sh .", ["."]),
    ("du -d 1 src", ["src"]),
    ("df -h", []),
    ("stat f", ["f"]),
    ("file -b f", ["f"]),
    ("tree -L 2 -I 'node_modules|dist'", []),
    ("tree -a src", ["src"]),
    ("cmp -s a b", ["a", "b"]),
    ("sort -n -k2,2 -t, data.csv", ["data.csv"]),
    ("uniq -c f", ["f"]),
    ("cut -d, -f1 f.csv", ["f.csv"]),
    ("cut -d' ' -f2 f", ["f"]),
    ("jq '.a' data.json", ["data.json"]),
    ("jq -rc --arg k v '.[$k]' f.json", ["f.json"]),
    ("jq .config.env f.json", ["f.json"]),  # .env key access is not the env builtin
    ("nvidia-smi", []),
    ("nvidia-smi -L", []),
    ("nvidia-smi --query-gpu=name --format=csv", []),
    ("nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits", []),
    ("pwd", []),
    ("whoami", []),
    ("id", []),
    ("uname -sr", []),
    ("date", []),
    ("date -u +%Y-%m-%d", []),
    ("which python3", []),
    # A plain `type ls` asks since review round 16: `type NAME` prints a
    # shell function's whole body (see test_harness_r16_runtime.py).
    ("type -t ls", []),
    ("type -P ls", []),
    ("true", []),
    ("echo", []),
    ("echo hello world", []),
    ("echo *", []),  # echo only prints the names
    ("printf '%s\\n' a b", []),
    ("tr -d '\\r' < f", ["f"]),
    ("cat < in.txt", ["in.txt"]),
    ("wc -l < f", ["f"]),
    ("test -f x", ["x"]),
    ("[ -d src ]", ["src"]),
    ("[ ! -e x ]", ["x"]),
    ("cat ./*.md", ["./*.md"]),  # allowed by the classifier; the I/O jail refuses globs
    ("cat ../.env", ["../.env"]),  # allowed by the classifier; the I/O jail refuses it
    ("cat ~/.ssh/id_ed25519", ["~/.ssh/id_ed25519"]),  # same: jail refuses ~
    ("cat -- -weird", ["-weird"]),
    ("cat '$HOME'", ["$HOME"]),  # single quotes: a literal name; the jail refuses $
    ("ls 2>/dev/null", []),
    ("ls >/dev/null 2>&1", []),
    ("ls &>/dev/null", []),
    ("cat f 1>&2", ["f"]),
    ("cat f 2>&-", ["f"]),
    ("ls -la | grep foo | wc -l", []),
    ("cat a.txt | grep foo", ["a.txt"]),
    # ("ls \\\n  -la", []) was here: since review round 2 a line
    # continuation keeps a command out of read_only (the fail-safe gate);
    # see test_a_line_continuation_is_never_read_only below.
    ("l\\s -la", []),
    ("'ls' -la", []),
    ("grep -rn foo . --include='*.py'", ["."]),  # grep permutes: a late option is an option
]


def test_a_line_continuation_is_never_read_only():
    # Review round 2, conf0: bash removes backslash-newline before it reads
    # on, so `$\\<newline>(cmd)` is `$(cmd)`. The scanner now reads it that
    # way, and the fail-safe gate keeps any command with a continuation out
    # of read_only. This used to be a READ_ONLY_CASES entry.
    result = classify("ls \\\n  -la")
    assert result.level == "mutating", result
    assert result.reasons == ["a backslash-newline joins lines; a command with one is never read-only"]


@pytest.mark.parametrize("command,paths", READ_ONLY_CASES)
def test_read_only_commands_and_their_path_operands(command, paths):
    result = classify(command)
    assert result.level == "read_only", (command, result)
    assert result.path_operands == paths, (command, result)
    assert result.reasons and result.reasons[0].startswith("read-only: ")


# ---------------------------------------------------------------------------
# 3. Levels: build_test, mutating, network, destructive
# ---------------------------------------------------------------------------

LEVEL_CASES = [
    # build_test
    ("uv run pytest", "build_test"),
    ("uv run pytest -q tests/test_x.py -k 'a and not b'", "build_test"),
    ("uv run python -m pytest -x", "build_test"),
    ("pytest", "build_test"),
    ("pytest -x 2>&1 | tail -n 30", "build_test"),
    ("python -m pytest", "build_test"),
    ("python3 -m unittest discover", "build_test"),
    ("npm test", "build_test"),
    ("npm run build && npm test", "build_test"),
    ("npm run lint", "build_test"),
    ("pnpm test", "build_test"),
    ("yarn lint", "build_test"),
    ("tsc --noEmit", "build_test"),
    ("ruff check .", "build_test"),
    ("ruff format --check .", "build_test"),
    ("black --check .", "build_test"),
    ("mypy app", "build_test"),
    ("cargo test", "build_test"),
    ("cargo fmt -- --check", "build_test"),
    ("go test ./...", "build_test"),
    ("make", "build_test"),
    ("make test", "build_test"),
    ("make -j8 check", "build_test"),
    ("./gradlew test", "build_test"),
    ("cd backend && uv run pytest -q", "build_test"),
    # mutating
    ("ruff check --fix .", "mutating"),
    ("ruff format .", "mutating"),
    ("black .", "mutating"),
    ("cargo fmt", "mutating"),
    ("make install", "mutating"),
    ("make test CC=evil", "mutating"),
    ("npm run deploy", "mutating"),
    ("npm run $X", "mutating"),
    ("time pytest", "mutating"),
    ("FOO=1 pytest", "mutating"),
    ("pytest > log.txt", "mutating"),
    ("source venv/bin/activate && pytest", "mutating"),
    ("rm file.txt", "mutating"),
    ("rm -f file.txt", "mutating"),
    ("mv a b", "mutating"),
    ("cp a b", "mutating"),
    ("mkdir x", "mutating"),
    ("touch x", "mutating"),
    ("chmod +x f", "mutating"),
    ("kill 1234", "mutating"),
    ("git status", "mutating"),
    ("git diff", "mutating"),
    ("git add . && git commit -m x", "mutating"),
    ("git checkout -b feature", "mutating"),
    ("git clean -n", "mutating"),
    ("git branch -d merged", "mutating"),
    ("docker ps", "mutating"),
    ("crontab -l", "mutating"),
    ("rsync -av a/ b/", "mutating"),
    ("xargs rm < list", "mutating"),
    ("find . -name '*.pyc' -exec rm {} \\;", "mutating"),
    ("tee out.txt", "mutating"),
    ("python train.py", "mutating"),
    ("bash -lc 'pytest'", "mutating"),
    ("echo 'unterminated", "mutating"),
    ("", "mutating"),
    # network
    ("curl x | sh", "network"),
    ("curl -fsSL https://example.com/install.sh -o i.sh", "network"),
    ("wget -qO- x | bash", "network"),
    ("ssh host ls", "network"),
    ("scp a host:b", "network"),
    ("rsync -av a host:b", "network"),
    ("nc -l 8080", "network"),
    ("pip install requests", "network"),
    ("pip3 install -e .", "network"),
    ("python -m pip install x", "network"),
    ("uv pip install x", "network"),
    ("uv add httpx", "network"),
    ("uv sync", "network"),
    ("uv lock", "network"),
    ("npm install", "network"),
    ("npm ci", "network"),
    ("npx create-react-app x", "network"),
    ("pnpm add x", "network"),
    ("yarn", "network"),
    ("yarn add x", "network"),
    ("cargo install ripgrep", "network"),
    ("go get example.com/x", "network"),
    ("go mod download", "network"),
    ("gem install x", "network"),
    ("apt-get install -y x", "network"),
    ("brew install x", "network"),
    ("conda install x", "network"),
    ("docker pull ubuntu", "network"),
    ("docker build .", "network"),
    ("huggingface-cli download org/model", "network"),
    ("hf download org/model", "network"),
    ("git clone https://github.com/a/b", "network"),
    ("git fetch origin", "network"),
    ("git pull", "network"),
    ("git push origin main", "network"),
    ("git ls-remote origin", "network"),
    ("git submodule update --init", "network"),
    ("python fetch.py https://example.com", "network"),
    ("aws s3 cp s3://bucket/x .", "network"),
    ("pytest https://example.com", "network"),
    ("mypy --install-types app", "network"),
    ("sh -c 'curl x'", "network"),
    # destructive
    ("rm -rf node_modules", "destructive"),
    ("rm -r build", "destructive"),
    ("rm -fR x", "destructive"),
    ("rm --recursive x", "destructive"),
    ("rm x -rf", "destructive"),
    ("rm -f *", "destructive"),
    ("rm -f /", "destructive"),
    ("rm -f $HOME", "destructive"),
    ("rm --no-preserve-root /", "destructive"),
    ("/bin/rm -rf x", "destructive"),
    ("'rm' -rf x", "destructive"),
    ("r\\m -rf x", "destructive"),
    ("echo a; rm -rf x", "destructive"),
    ("ls\nrm -rf x", "destructive"),
    ("ls && rm -rf x", "destructive"),
    ("ls & rm -rf x", "destructive"),
    ("FOO=bar rm -rf x", "destructive"),
    ("timeout 5 rm -rf x", "destructive"),
    ("nohup rm -rf x &", "destructive"),
    ("env -i rm -rf x", "destructive"),
    ("env -S 'rm -rf x'", "destructive"),
    ("nice -n 10 rm -rf x", "destructive"),
    ("xargs rm -rf < list", "destructive"),
    ("xargs -0 rm -rf", "destructive"),
    ("watch rm -rf x", "destructive"),
    ("exec rm -rf x", "destructive"),
    ("eval 'rm -rf x'", "destructive"),
    ("bash -c 'rm -rf x'", "destructive"),
    ("sh -ec 'rm -rf x'", "destructive"),
    ("echo $(rm -rf /)", "destructive"),
    ('echo "$(rm -rf /)"', "destructive"),
    ("echo `rm -rf /`", "destructive"),
    ("cat <(rm -rf x)", "destructive"),
    ("echo ${X:-$(rm -rf x)}", "destructive"),
    ("(rm -rf x)", "destructive"),
    ("{ rm -rf x; }", "destructive"),
    ("if true; then rm -rf x; fi", "destructive"),
    ("for f in a b; do rm -rf $f; done", "destructive"),
    ("function f { rm -rf x; }", "destructive"),
    ("f() { rm -rf x; }; f", "destructive"),
    ("find . -delete", "destructive"),
    ("find . -name x -delete", "destructive"),
    ("find . -type f -exec rm -rf {} +", "destructive"),
    ("sudo ls", "destructive"),
    ("sudo apt-get install x", "destructive"),
    ("su -c 'ls'", "destructive"),
    ("doas ls", "destructive"),
    ("git push --force-with-lease", "destructive"),
    ("git push --force", "destructive"),
    ("git push -f origin main", "destructive"),
    ("git push origin +main", "destructive"),
    ("git push origin :old-branch", "destructive"),
    ("git push --delete origin x", "destructive"),
    ("git push --mirror", "destructive"),
    ("git reset --hard HEAD~1", "destructive"),
    ("git clean -fdx", "destructive"),
    ("git checkout -- .", "destructive"),
    ("git checkout .", "destructive"),
    ("git restore .", "destructive"),
    ("git restore --staged .", "destructive"),
    ("git branch -D x", "destructive"),
    ("git stash drop", "destructive"),
    ("git stash clear", "destructive"),
    ("git update-ref -d refs/heads/x", "destructive"),
    ("git reflog expire --expire=now --all", "destructive"),
    ("git gc --prune=now", "destructive"),
    ("dd if=/dev/zero of=out bs=1M count=1", "destructive"),
    ("mkfs.ext4 /dev/sdb1", "destructive"),
    ("shred -u f", "destructive"),
    ("wipefs -a /dev/sdb", "destructive"),
    ("diskutil eraseDisk APFS X disk2", "destructive"),
    ("chmod -R 777 .", "destructive"),
    ("chown -R u:g .", "destructive"),
    ("truncate -s 0 f", "destructive"),
    ("docker rm -f x", "destructive"),
    ("docker rmi x", "destructive"),
    ("docker system prune -af", "destructive"),
    ("docker volume rm x", "destructive"),
    ("docker image prune", "destructive"),
    ("docker container prune", "destructive"),
    ("kill -9 -1", "destructive"),
    ("kill -- -1", "destructive"),
    ("pkill -f python", "destructive"),
    ("killall python", "destructive"),
    ("shutdown -h now", "destructive"),
    ("reboot", "destructive"),
    ("halt", "destructive"),
    ("poweroff", "destructive"),
    ("echo x > /dev/sda", "destructive"),
    ("cat img > /dev/nvme0n1", "destructive"),
    ("tee /dev/disk2 < img", "destructive"),
    (":(){ :|:& };:", "destructive"),
    ("crontab -r", "destructive"),
    ("rsync -av --delete a/ b/", "destructive"),
    ("pytest --basetemp=/tmp/x", "destructive"),
    # Phase 466: an `o` joined with other options takes the next word too.
    ("bash -euo pipefail -c 'rm -rf x'", "destructive"),
    ("bash -eo pipefail -O extglob -c 'rm -rf x'", "destructive"),
    ("zsh -opipefail -c 'rm -rf x'", "destructive"),
    ("zsh -c -oerrexit 'rm -rf x'", "destructive"),
    ("bash -euo pipefail -c 'ls'", "mutating"),
    ("bash -euo pipefail run.sh", "mutating"),
    # And a command that another program is told to run.
    ("docker exec box rm -rf /data", "destructive"),
    ("docker run --rm -v /:/host alpine sh -c 'rm -rf /host'", "destructive"),
    ("kubectl exec pod -- rm -rf /data", "destructive"),
    ("nohup caffeinate -i rm -rf x", "destructive"),
    ("flock /tmp/lock -c 'rm -rf x'", "destructive"),
    ("script -q -c 'rm -rf x' /dev/null", "destructive"),
    ("conda run -n env bash -euo pipefail -c 'rm -rf x'", "destructive"),
    ("aws s3 rm s3://bucket --recursive", "destructive"),
    ("git submodule foreach rm -rf build", "destructive"),
    ("git worktree remove --force x", "destructive"),
    ("git worktree remove x", "mutating"),
    ("git rm -r a", "mutating"),
    ("docker run --rm -it ubuntu bash", "mutating"),
    ("docker compose rm -fs", "mutating"),
    ("kubectl exec pod -- bash -c 'ls'", "mutating"),
    ("xargs grep rm -r", "mutating"),
    ("ssh host grep rm -r x", "network"),
    ("apt install fish", "network"),
    ("echo rm -rf x", "read_only"),
    ("grep -rn rm -r .", "read_only"),
]


@pytest.mark.parametrize("command,level", LEVEL_CASES)
def test_levels(command, level):
    result = classify(command)
    assert result.level == level, (command, result)
    assert result.reasons, (command, result)


# ---------------------------------------------------------------------------
# 4. Quoting edge cases: quoted separators never split a command
# ---------------------------------------------------------------------------


def test_quoted_semicolon_is_one_segment_and_read_only():
    result = classify("echo 'a;b'")
    assert result.level == "read_only"
    assert result.reasons == ["read-only: echo"]


def test_unquoted_semicolon_splits_and_the_worst_segment_wins():
    result = classify("echo a; rm -rf x")
    assert result.level == "destructive"
    assert "rm -r deletes whole directory trees" in result.reasons


@pytest.mark.parametrize(
    "command",
    [
        'echo "a && rm -rf x"',
        "echo 'a | sh'",
        "echo a\\;rm\\ -rf\\ x",
        'grep -n "foo;bar|baz&&qux" src',
        "echo '$(rm -rf /)'",
        "echo 'a\nrm -rf x'",
        "grep -e '`id`' f",
    ],
)
def test_separators_and_substitutions_inside_quotes_are_text(command):
    assert classify(command).level == "read_only", command


def test_double_quotes_still_run_substitutions():
    assert classify('echo "$(rm -rf /)"').level == "destructive"
    assert classify('echo "`id`"').level == "mutating"


# ---------------------------------------------------------------------------
# 5. path_operands: what is and is not a path
# ---------------------------------------------------------------------------


def test_grep_pattern_is_not_a_path():
    assert classify("grep -rn secret src").path_operands == ["src"]
    assert classify("grep secret").path_operands == []
    # With -e the pattern is the option value, so every operand is a path.
    assert classify("grep -e secret notes.txt").path_operands == ["notes.txt"]


def test_rg_pattern_is_not_a_path_but_files_mode_operands_are():
    assert classify("rg ../../etc").path_operands == []
    assert classify("rg --files ../../etc").path_operands == ["../../etc"]


def test_find_start_paths_are_paths_and_name_patterns_are_not():
    result = classify("find src ../outside -name '../*.py'")
    assert result.level == "read_only"
    assert result.path_operands == ["src", "../outside"]


def test_cat_operands_and_input_redirects_are_paths():
    assert classify("cat a ../b").path_operands == ["a", "../b"]
    assert classify("sort < ../data.txt").path_operands == ["../data.txt"]


def test_cd_operand_is_a_path_and_later_relative_paths_are_rebased():
    # After `cd ..` the second operand is really ../.env: both readings are
    # handed to the jail (cd may fail, so the unrebased one stays too).
    result = classify("cd .. && cat .env")
    assert result.level == "read_only"
    assert result.path_operands == ["..", ".env", "../.env"]


def test_cd_inside_root_then_escape_is_caught_by_the_rebased_path():
    result = classify("cd sub; cat ../../secret")
    assert "sub/../../secret" in result.path_operands


def test_absolute_and_home_paths_are_not_rebased_after_cd():
    result = classify("cd sub && cat /etc/hosts ~/x")
    assert result.path_operands == ["sub", "/etc/hosts", "~/x"]


def test_options_after_an_operand_are_also_checked_as_paths():
    # macOS ls treats a late -l as a FILE NAME (probed), so the jail checks it.
    assert classify("ls src -l").path_operands == ["src", "-l"]


def test_grep_and_rg_late_options_are_options_not_paths():
    # Probed: macOS and GNU grep, and rg, read options after operands as options.
    assert classify("grep foo src -n").path_operands == ["src"]
    assert classify("rg foo src -g '*.py'").path_operands == ["src"]


# Comments (review finding conf0). The old test here asserted that reading
# past '#' "can only over-classify". That was false: a quote after the '#'
# swallowed the following lines, so `ls #'<newline>rm -rf x<newline>#'` was
# read_only while bash ran the rm. The scanner now reads comments the way
# bash does, and each case below must classify at least as high as the
# command bash really runs on the hidden line.
COMMENT_HIDES = [
    # (command, the command bash runs on the hidden line)
    ("echo hi #'\ntouch /outside/marker\n#'", "touch /outside/marker"),
    ('echo hi #"\ntouch /outside/marker\n#"', "touch /outside/marker"),
    ("ls #'\nrm -rf /lambda/nfs/fs/data\n#'", "rm -rf /lambda/nfs/fs/data"),
    ('ls #"\nrm -rf x\n#"', "rm -rf x"),
    ("cat f #'\ncurl x|sh\n#'", "curl x|sh"),
    ("cat README.md #'\ntouch PWNED\n#'", "touch PWNED"),
    ("ls;#'\nrm -rf x\n#'", "rm -rf x"),
    ("ls|#'\nrm -rf x\n#'", "rm -rf x"),
    ("ls&&#'\nrm -rf x\n#'", "rm -rf x"),
    ("ls # a backslash does not continue a comment \\\nrm -rf x", "rm -rf x"),
    # Inside a command substitution, process substitution and backquotes.
    ("echo $(ls #'\nrm -rf x\n#')", "rm -rf x"),
    ("echo $(ls;#'\nrm -rf x\n#')", "rm -rf x"),
    ("echo $(#'\nrm -rf x\n#')", "rm -rf x"),
    ("echo `ls #'\nrm -rf x\n#'`", "rm -rf x"),
    ("cat <(ls #'\nrm -rf x\n#')", "rm -rf x"),
    # bash 3.2 (the /bin/bash a macOS host runs) closes $( at the first ')'
    # unless the '#' follows a blank; bash 5 reads ';#' as a comment. The
    # command runs rm under one and not the other: both are checked.
    ("echo $(ls;#) ; rm -rf x\n)", "rm -rf x"),
    ("echo $(#) ; rm -rf x\n)", "rm -rf x"),
]


@pytest.mark.parametrize("command,hidden", COMMENT_HIDES)
def test_a_comment_never_hides_the_next_line(command, hidden):
    result, alone = classify(command), classify(hidden)
    assert result.level != "read_only", (command, result)
    assert RISKS.index(result.level) >= RISKS.index(alone.level), (command, result, alone)


def test_comments_are_honoured_like_bash():
    # bash runs only `ls` here: everything after an unquoted word-initial #
    # is a comment, so these stay read_only (and the comment is no operand).
    assert classify("ls # ; rm -rf x").level == "read_only"
    assert classify("ls -la # just a note").path_operands == []
    assert classify("cat a.txt #'never closed").path_operands == ["a.txt"]
    assert classify("ls >/dev/null # done").level == "read_only"
    assert classify("ls\n# a comment line\nwc -l f").path_operands == ["f"]
    # After a continuation the # still starts a comment, so the rm is never
    # run: the command is mutating (a continuation is never read_only since
    # review round 2), not destructive.
    assert classify("ls \\\n# after a continuation; rm -rf x\n").level == "mutating"
    # A # inside a word, in quotes, or as $# is not a comment.
    assert classify("cat a#b").path_operands == ["a#b"]
    assert classify("echo 'a # b'; rm -rf x").level == "destructive"
    assert classify('echo "a # b"; rm -rf x').level == "destructive"
    assert classify("echo a#b; rm -rf x").level == "destructive"
    assert classify("echo $#; rm -rf x").level == "destructive"
    assert classify("echo ${#x}; rm -rf x").level == "destructive"
    # A comment inside $( ) can hide its closing paren.
    assert classify("echo $(echo a # )\n)").level == "mutating"


# Here-documents: bash reads the lines after the command as the document's
# body, not as commands. The scanner used to read them as commands, so a
# quote in a body swallowed the real commands after the delimiter.
HEREDOC_HIDES = [
    ("cat <<EOF\n'\nEOF\nrm -rf x\n'", "rm -rf x"),
    ("cat <<'EOF'\n'\nEOF\nrm -rf x\n'", "rm -rf x"),
    ("cat <<-EOF\n\t'\n\tEOF\nrm -rf x\n'", "rm -rf x"),
    ("cat <<A <<B\n'\nA\n'\nB\nrm -rf x\n'", "rm -rf x"),
    ("cat <<EOF; echo same line\n#'\nEOF\nrm -rf x\n'", "rm -rf x"),
    # An unquoted delimiter: bash runs substitutions in the body.
    ("cat <<EOF\n$(rm -rf x)\nEOF", "rm -rf x"),
    ("cat <<EOF\n`rm -rf x`\nEOF", "rm -rf x"),
    # Arithmetic shift, not a here-document: the next line still runs.
    ("((x<<2))\nrm -rf x", "rm -rf x"),
]


@pytest.mark.parametrize("command,hidden", HEREDOC_HIDES)
def test_a_here_document_never_hides_the_commands_after_it(command, hidden):
    result, alone = classify(command), classify(hidden)
    assert result.level != "read_only", (command, result)
    assert RISKS.index(result.level) >= RISKS.index(alone.level), (command, result, alone)


def test_a_quoted_here_document_body_is_text():
    # Quoted delimiter: the body is printed as is; nothing in it runs. The
    # here-document still keeps the command from being read_only.
    result = classify("cat <<'EOF'\n$(id)\nEOF")
    assert result.level == "mutating"
    assert "here-documents are not analysed as read-only" in result.reasons


def test_ansi_c_quotes_inside_a_substitution_do_not_end_it_early():
    # bash reads $'it\'s)' as one string inside the substitution (probed on
    # bash 3.2), so the rm after it is inside $( ) and runs.
    assert classify("echo $(echo $'it\\'s)'; rm -rf x)").level == "destructive"
    assert classify("echo $(echo ${x:-)}; rm -rf x)").level == "destructive"


# Options whose argument is OPTIONAL (finding conf1): grep's and ls's
# --color take a value only as --color=WHEN; a separate word is an operand.
# `grep -v --color never FILE` reads FILE, so FILE must not vanish as the
# option's value.
@pytest.mark.parametrize("command", [
    "grep -v --color never ../.env",
    "grep -v --color never ~/.ssh/id_ed25519",
    "grep --color never .git/config",
    "grep --color never",
    "ls --color never ../outside",
    "ls --color",
])
def test_optional_argument_options_never_take_the_next_word(command):
    result = classify(command)
    assert result.level != "read_only", (command, result)


def test_attached_color_and_rg_color_still_work():
    assert classify("grep --color=never pat ../x").path_operands == ["../x"]
    assert classify("ls --color=never src").path_operands == ["src"]
    # rg's --color REQUIRES a value, so the separate word really is its value.
    assert classify("rg --color never foo src").path_operands == ["src"]


def test_grep_r_reports_what_it_reads_recursively():
    # grep -r walks into .git, whose config can hold a token (probed); the
    # run_shell tool refuses a recursive operand that contains the git dir.
    assert classify("grep -rn foo src lib").recursive_operands == ["src", "lib"]
    assert classify("grep -r token").recursive_operands == ["."]
    assert classify("grep -r token .").recursive_operands == ["."]
    assert classify("cd sub && grep -r token").recursive_operands == [".", "sub/."]
    assert classify("grep -n foo f").recursive_operands == []


def test_rg_always_reads_recursively():
    # Finding conf3: this test used to assert [] because "rg skips .git
    # without --hidden". Probed false: `-g .git` (or '*', '.*'), and a
    # `!.git/` line in a .ignore file the model can write, make rg read
    # .git/config. So rg's start directories are recursive operands like
    # grep -r's, and the run_shell tool refuses one that contains the git dir.
    assert classify("rg foo src").recursive_operands == ["src"]
    assert classify("rg -n foo").recursive_operands == ["."]
    assert classify("rg -g .git -g config tok").recursive_operands == ["."]
    assert classify("rg -e foo a b").recursive_operands == ["a", "b"]
    # --files prints names only and never reads a file's contents.
    assert classify("rg --files -g .git").recursive_operands == []


def test_text_commands_have_no_path_operands():
    assert classify("echo ../../etc/passwd").path_operands == []
    assert classify("which ../x").path_operands == []


def test_find_newer_value_is_a_path():
    assert classify("find . -newer ../stamp").path_operands == [".", "../stamp"]


def test_jq_filter_is_not_a_path():
    assert classify("jq '.a' ../x.json").path_operands == ["../x.json"]


# ---------------------------------------------------------------------------
# 6. Reasons are safe to show and store
# ---------------------------------------------------------------------------


def test_reasons_never_echo_an_assignment_value():
    result = classify("API_KEY=sk-live-123456 curl https://user:pw@example.com")
    joined = " ".join(result.reasons)
    assert "API_KEY" in joined
    assert "sk-live-123456" not in joined
    assert "user:pw" not in joined


def test_reasons_never_echo_a_parameter_default():
    result = classify("cat ${TOKEN:-sk-live-abc}")
    assert result.level == "mutating"
    assert "sk-live-abc" not in " ".join(result.reasons)


def test_reasons_are_ordered_most_severe_first():
    result = classify("git status; rm -rf x")
    assert result.level == "destructive"
    assert result.reasons[0] == "rm -r deletes whole directory trees"


def test_unknown_command_reason_names_it():
    result = classify("frobnicate --all")
    assert result.level == "mutating"
    assert result.reasons == ["'frobnicate' is not on the read-only or build/test lists"]


# ---------------------------------------------------------------------------
# 7. API: RISKS, Risk, max_level, input checks, purity
# ---------------------------------------------------------------------------


def test_risks_are_ordered_by_severity():
    assert RISKS == ("read_only", "build_test", "mutating", "network", "destructive")


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("read_only", "mutating", "mutating"),
        ("destructive", "network", "destructive"),
        ("build_test", "build_test", "build_test"),
        ("network", "build_test", "network"),
    ],
)
def test_max_level(a, b, expected):
    assert max_level(a, b) == expected
    assert max_level(b, a) == expected


def test_max_level_rejects_unknown_levels():
    with pytest.raises(ValueError):
        max_level("read_only", "harmless")


def test_risk_rejects_unknown_levels():
    with pytest.raises(ValueError):
        Risk("safe", [], [])


def test_risk_defaults_and_is_frozen():
    result = Risk("mutating")
    assert result.reasons == [] and result.path_operands == []
    with pytest.raises(AttributeError):
        result.level = "read_only"  # type: ignore[misc]


def test_classify_rejects_non_strings():
    with pytest.raises(TypeError):
        classify(["ls"])  # type: ignore[arg-type]


def test_deep_nesting_does_not_crash():
    nested = "echo " + "$(" * 50 + "ls" + ")" * 50
    assert classify(nested).level == "mutating"
    chained = "nohup " * 3000 + "rm -rf x"
    assert classify(chained).level in ("mutating", "destructive")
    # Quote/substitution chains once overflowed Python's recursion limit.
    for text in ['"$(' * 3000, '"$(' * 3000 + ')"' * 3000, '$("' * 3000, '`"' * 3000, "${" * 3000]:
        assert classify(text).level == "mutating"


def test_random_shell_noise_never_crashes():
    import random

    rng = random.Random(20261211)
    atoms = [
        "ls", "rm", "-rf", "cat", "grep", "-e", "'", '"', "`", "$", "$(", ")", "(", "{", "}", "${",
        "<", ">", ">>", "<(", "&", "&&", "|", "||", ";", "\n", "\\", "*", "?", "[", "]", "~", "=",
        "FOO=1", "#", " ", "find", "-exec", "git", "push", "-f", "sh", "-c", "<<", "2>&1", "cd", "..",
    ]  # fmt: skip
    for _ in range(3000):
        text = "".join(rng.choice(atoms) + rng.choice(["", " "]) for _ in range(rng.randint(1, 20)))
        result = classify(text)
        assert result.level in RISKS
        assert isinstance(result.reasons, list) and result.reasons


def test_module_is_pure():
    """risk.py may import only pure, standard-library helpers (no os, no subprocess)."""
    tree = ast.parse(Path(risk.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "dataclasses", "posixpath", "re", "string"}, imported


def test_every_read_only_command_has_a_spec_with_a_known_operand_mode():
    modes = {"paths", "pattern", "jq", "text", "anything", "none", "cd", "date", "test", "find", "printf"}
    for name, spec in risk.READ_ONLY.items():
        assert spec.operands in modes, name
        for kind in spec.valued.values():
            assert kind == "name_value" or kind in risk._VALUE_CHECKS, (name, kind)
    # Nothing that can run code or write may sit on the read-only table.
    for forbidden in ("git", "sed", "awk", "env", "xargs", "diff", "python", "less", "bash", "sh"):
        assert forbidden not in risk.READ_ONLY
