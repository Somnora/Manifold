import os
import re
from pathlib import Path

from .disk import replace_file

SSH_CONFIG_PATH = os.path.expanduser("~/.ssh/config")

def _get_block_delimiters(instance_id: str):
    start = f"# >>> manifold managed {instance_id} >>>"
    end = f"# <<< manifold managed {instance_id} <<<"
    return start, end

# The values in a block that came from a cloud: the instance id, the host
# and the login user. In ssh_config a space or a newline starts a new
# directive (a ProxyCommand line runs a local command), so each must be
# one plain token or nothing is written. Hosts are IPv4, IPv6 or DNS names.
_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_LOGIN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9._-]{0,31}$")


def _path(path: str) -> str:
    """A path as ssh_config takes it. Without quotes it ends at a space, and
    one line that ssh cannot read stops every ssh of this user. A % starts a
    placeholder there."""
    if any(sign in path for sign in '"\r\n'):
        raise ValueError(f"refusing to write an SSH config block: ssh cannot be "
                         f"told the path {path!r}")
    if os.name == "nt":
        path = path.replace("\\", "/")
    return '"' + path.replace("%", "%%") + '"'


def write_ssh_config_block(instance_id: str, host_ip: str, ssh_key_path: str | list[str],
                           known_hosts_path: str,
                           ssh_user: str = "ubuntu", ssh_port: int | None = None):
    # ssh_user and ssh_port are the managed connection's own dial target
    # (Phase 117): an IDE has to log in the way Manifold does, and not every
    # cloud logs in as ubuntu on port 22. No Port line is written for the
    # default port, so a Lambda or GCP block is what it always was.
    for what, value, rule in (("instance id", instance_id, _TOKEN_RE),
                              ("host", host_ip, _TOKEN_RE),
                              ("login user", ssh_user, _LOGIN_RE)):
        if not isinstance(value, str) or not rule.match(value):
            raise ValueError(
                f"refusing to write an SSH config block: the {what} "
                f"{value!r} is not a plain {what}")
    start, end = _get_block_delimiters(instance_id)
    port_line = f"    Port {int(ssh_port)}\n" if ssh_port else ""
    # Several where nobody wrote down which one opens the machine: ssh tries each.
    files = [ssh_key_path] if isinstance(ssh_key_path, str) else ssh_key_path
    key_lines = "".join(f"    IdentityFile {_path(file)}\n" for file in files)
    block = f"""{start}
Host manifold-{instance_id}
    HostName {host_ip}
    User {ssh_user}
{port_line}{key_lines}    IdentitiesOnly yes
    StrictHostKeyChecking yes
    UserKnownHostsFile {_path(known_hosts_path)}
{end}
"""
    
    os.makedirs(os.path.dirname(SSH_CONFIG_PATH), exist_ok=True)
    
    if not os.path.exists(SSH_CONFIG_PATH):
        replace_file(Path(SSH_CONFIG_PATH), block)
        return
        
    with open(SSH_CONFIG_PATH, "r", encoding="utf-8") as f:
        content = f.read()
        
    pattern = re.compile(rf"{re.escape(start)}.*?{re.escape(end)}\n?", re.DOTALL)
    if pattern.search(content):
        new_content = pattern.sub(lambda _old: block, content)
    else:
        new_content = content.rstrip() + "\n\n" + block
        
    replace_file(Path(SSH_CONFIG_PATH), new_content)
    os.chmod(SSH_CONFIG_PATH, 0o600)

def remove_ssh_config_block(instance_id: str):
    if not os.path.exists(SSH_CONFIG_PATH):
        return
        
    start, end = _get_block_delimiters(instance_id)
    with open(SSH_CONFIG_PATH, "r", encoding="utf-8") as f:
        content = f.read()
        
    pattern = re.compile(rf"{re.escape(start)}.*?{re.escape(end)}\n?", re.DOTALL)
    if pattern.search(content):
        new_content = pattern.sub("", content)
        replace_file(Path(SSH_CONFIG_PATH), new_content)

def get_ide_urls(instance_id: str):
    alias = f"manifold-{instance_id}"
    vscode_url = f"vscode://vscode-remote/ssh-remote+{alias}/workspace/ephemeral"
    cursor_url = f"cursor://vscode-remote/ssh-remote+{alias}/workspace/ephemeral"
    ssh_command = f"ssh {alias}"
    return {
        "vscode_url": vscode_url,
        "cursor_url": cursor_url,
        "ssh_alias": alias,
        "ssh_command": ssh_command
    }
