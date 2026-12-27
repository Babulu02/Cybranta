"""Scored regex rule table and simulated Debian 12 shell state (no host execution)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import posixpath
import re
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class ShellState:
    """Simulated in-memory filesystem & shell state for a single honeypot session."""

    user: str = "root"
    hostname: str = "debian12"
    cwd: str = "/root"
    files: Dict[str, str] = field(
        default_factory=lambda: {
            "/root/.bashrc": "# ~/.bashrc",
            "/root/.profile": "# ~/.profile",
            "/etc/issue": "Debian GNU/Linux 12 \\n \\l",
            "/etc/passwd": "root:x:0:0:root:/root:/bin/bash\ndaemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin",
        }
    )
    dirs: set[str] = field(default_factory=lambda: {"/", "/root", "/tmp", "/var", "/var/tmp", "/etc", "/bin", "/home"})
    history: List[Tuple[str, str]] = field(default_factory=list)

    def state_hash(self) -> str:
        """Deterministic hash of current shell state for router caching."""
        payload = f"{self.user}|{self.hostname}|{self.cwd}|{sorted(self.files.items())}|{sorted(self.dirs)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def resolve(self, path: str) -> str:
        p = path.strip().strip('"').strip("'")
        if p == "~":
            p = "/root"
        elif p.startswith("~/"):
            p = "/root/" + p[2:]
        if not p.startswith("/"):
            p = posixpath.join(self.cwd, p)
        return posixpath.normpath(p)

    def list_dir(self, path: Optional[str] = None) -> List[str]:
        target = self.resolve(path) if path else self.cwd
        prefix = "/" if target == "/" else target + "/"
        items = set()
        for f in self.files:
            if f.startswith(prefix):
                rest = f[len(prefix):]
                if "/" not in rest and rest:
                    items.add(rest)
        for d in self.dirs:
            if d != target and d.startswith(prefix):
                rest = d[len(prefix):]
                if "/" not in rest and rest:
                    items.add(rest)
        return sorted(items)

    def summary(self) -> str:
        recent_files = sorted(k for k in self.files if k.startswith(self.cwd))[:10]
        return f"user={self.user} host={self.hostname} cwd={self.cwd} local_files={recent_files}"


@dataclass
class RuleMatch:
    rule_id: str
    score: float
    reply: str


@dataclass
class CommandRule:
    rule_id: str
    pattern: re.Pattern
    base_score: float
    handler: Callable[[str, re.Match, ShellState], str]


def _handle_cd(cmd: str, m: re.Match, st: ShellState) -> str:
    arg = (m.group(1) or "").strip()
    target = "/root" if not arg else st.resolve(arg)
    st.cwd = target
    st.dirs.add(target)
    return ""


def _handle_pwd(cmd: str, m: re.Match, st: ShellState) -> str:
    return st.cwd


def _handle_ls(cmd: str, m: re.Match, st: ShellState) -> str:
    arg = (m.group(1) or "").strip()
    parts = [p for p in arg.split() if not p.startswith("-") and not p.startswith("$(")]
    target = parts[0] if parts else None
    items = st.list_dir(target)
    if "-l" in cmd:
        if not items:
            return "total 0"
        return "\n".join(f"-rw-r--r-- 1 {st.user} {st.user} 0 Oct 15 12:00 {it}" for it in items)
    return "  ".join(items)


def _handle_touch(cmd: str, m: re.Match, st: ShellState) -> str:
    target = st.resolve(m.group(1))
    st.files[target] = ""
    return ""


def _handle_mkdir(cmd: str, m: re.Match, st: ShellState) -> str:
    arg = m.group(1).strip().split()[-1]
    target = st.resolve(arg)
    st.dirs.add(target)
    return ""


def _handle_echo_redir(cmd: str, m: re.Match, st: ShellState) -> str:
    content = m.group(1).strip().strip('"').strip("'")
    target = st.resolve(m.group(2))
    st.files[target] = content
    return ""


def _handle_cat(cmd: str, m: re.Match, st: ShellState) -> str:
    target = st.resolve(m.group(1))
    if target in st.files:
        return st.files[target]
    return f"cat: {m.group(1)}: No such file or directory"


def _handle_rm(cmd: str, m: re.Match, st: ShellState) -> str:
    arg = m.group(1).strip().split()[-1]
    target = st.resolve(arg)
    st.files.pop(target, None)
    return ""


def build_top50_rules() -> List[CommandRule]:
    """Compiled regex rules covering the ~50 most frequent PHANTOMGRID commands + stateful ops."""
    specs: List[Tuple[str, str, float, Callable[[str, re.Match, ShellState], str]]] = [
        ("R_ECHO_OK_HEX", r'^echo\s+-e\s+"\\x6f\\x6b"\s*$', 1.00, lambda c, m, s: "ok"),
        ("R_ECHO_XSEC", r"^echo\s+xsec\s*$", 1.00, lambda c, m, s: "xsec"),
        ("R_ECHO_OK", r"^echo\s+ok\s*$", 1.00, lambda c, m, s: "OK"),
        ("R_ECHO_TEST", r"^echo\s+test\s*$", 1.00, lambda c, m, s: "TEST"),
        ("R_ECHO_SSHOLE", r"^echo\s+'SSHOLE_", 0.95, lambda c, m, s: c.replace("echo ", "").replace("'", "").replace('"', "")),
        ("R_ECHO_REDIR", r"^echo\s+(.+?)\s*>{1,2}\s*(\S+)\s*$", 0.92, _handle_echo_redir),
        ("R_UNAME_BIN", r"^/bin/\./uname\s+-s\s+-v\s+-n\s+-r\s+-m\s*$", 1.00, lambda c, m, s: "Linux debian12 #1 SMP PREEMPT_DYNAMIC Debian 6.1.0-18 x86_64"),
        ("R_UNAME_A", r"^uname(\s+-a|\s+-s\s+-v\s+-n\s+-r\s+-m)?\s*$", 0.98, lambda c, m, s: "Linux debian12 6.1.0-18-amd64 #1 SMP PREEMPT_DYNAMIC x86_64 GNU/Linux"),
        ("R_UNAME_SM", r"^uname\s+-s\s+-m\s*$", 1.00, lambda c, m, s: "Linux x86_64"),
        ("R_UNAME_M", r"^uname\s+-m\s*$", 1.00, lambda c, m, s: "x86_64"),
        ("R_CPUINFO_CNT", r"^cat\s+/proc/cpuinfo\s*\|\s*grep\s+(model\s*\|\s*grep\s+)?name\s*\|\s*wc\s+-l", 0.98, lambda c, m, s: "2"),
        ("R_CPUINFO_MODEL", r"^cat\s+/proc/cpuinfo\s*\|\s*grep\s+name\s*\|\s*head\s+-n\s+1", 0.98, lambda c, m, s: "Intel(R) Xeon(R) CPU @ 2.20GHz"),
        ("R_LSCPU", r"^lscpu\s*\|\s*grep\s+Model", 0.98, lambda c, m, s: "Model name:                           Intel(R) Xeon(R) CPU @ 2.20GHz"),
        ("R_FREE_MEM", r"^free\s+-m\s*\|\s*grep\s+Mem", 0.98, lambda c, m, s: "3912 412 2840 12 660 3210"),
        ("R_DF_H", r"^df\s+-h", 0.95, lambda c, m, s: "20G"),
        ("R_WHOAMI", r"^whoami\s*$", 1.00, lambda c, m, s: s.user),
        ("R_ID", r"^id\s*$", 1.00, lambda c, m, s: "uid=0(root) gid=0(root) groups=0(root)" if s.user == "root" else f"uid=1000({s.user}) gid=1000({s.user})"),
        ("R_W", r"^w\s*$", 1.00, lambda c, m, s: " 12:00:01 up 14 days,  1 user,  load average: 0.02, 0.01, 0.00"),
        ("R_TOP", r"^top\s*$", 1.00, lambda c, m, s: "top - 12:00:01 up 14 days,  1 user,  load average: 0.02, 0.01, 0.00\nTasks:  84 total,   1 running,  83 sleeping"),
        ("R_CRONTAB", r"^crontab\s+-l\s*$", 1.00, lambda c, m, s: f"no crontab for {s.user}"),
        ("R_WHICH_LS", r"^which\s+ls\s*$", 1.00, lambda c, m, s: "/usr/bin/ls"),
        ("R_LS_WHICH", r"^ls\s+-lh\s+\$\(which\s+ls\)\s*$", 1.00, lambda c, m, s: "-rwxr-xr-x 1 root root 139K Sep 20  2023 /usr/bin/ls"),
        ("R_CAT_ISSUE", r"^cat\s+/etc/issue\s*$", 1.00, lambda c, m, s: "Debian GNU/Linux 12 \\n \\l"),
        ("R_PS", r"^ps(\s+aux)?\s*$", 0.95, lambda c, m, s: "  PID TTY          TIME CMD\n  412 pts/0    00:00:00 bash\n  489 pts/0    00:00:00 ps"),
        ("R_IP_ADDR", r"^ip\s+(a|addr|add|address)\s*$", 0.95, lambda c, m, s: "1: lo: <LOOPBACK,UP> mtu 65536\n    inet 127.0.0.1/8 scope host lo\n2: eth0: <BROADCAST,MULTICAST,UP> mtu 1500\n    inet 10.128.0.2/32 scope global eth0"),
        ("R_CHATTR_SSH", r"^cd\s+~;\s*chattr\s+-ia\s+\.ssh", 0.98, lambda c, m, s: ""),
        ("R_SSH_KEY_INJECT", r"^cd\s+~\s*&&\s*rm\s+-rf\s+\.ssh\s*&&\s*mkdir\s+\.ssh", 0.98, lambda c, m, s: ""),
        ("R_CHPASSWD", r'^echo\s+"root:<REDACTED-PASSWORD>"\|chpasswd', 0.98, lambda c, m, s: ""),
        ("R_PASSWD_PIPE", r"^echo\s+(-e\s+)?\"<REDACTED-PASSWORD>\"\|passwd", 0.98, lambda c, m, s: "passwd: password updated successfully"),
        ("R_PASSWD_PROMPT", r"^(Enter|Retype)\s+new\s+UNIX\s+", 0.95, lambda c, m, s: ""),
        ("R_RM_SECURE_SH", r"^rm\s+-rf\s+/tmp/secure\.sh;", 0.98, lambda c, m, s: ""),
        ("R_ARCH_ECHO", r"^echo\s+1\s*>\s*/dev/null\s*&&\s*cat\s+/bin/echo", 0.95, lambda c, m, s: "ELF"),
        ("R_STAGE_HEAD", r"^head\s+-c\s+\d+\s*>\s*/tmp/(\S+)", 0.92, lambda c, m, s: ""),
        ("R_APT_UPDATE", r"^(sudo\s+)?apt-get\s+update", 0.90, lambda c, m, s: "Hit:1 http://deb.debian.org/debian bookworm InRelease\nReading package lists... Done"),
        ("R_PWD", r"^pwd\s*$", 1.00, _handle_pwd),
        ("R_CD", r"^cd(?:\s+(.*))?$", 0.95, _handle_cd),
        ("R_LS", r"^ls(?:\s+(.*))?$", 0.92, _handle_ls),
        ("R_TOUCH", r"^touch\s+(\S+)\s*$", 0.95, _handle_touch),
        ("R_MKDIR", r"^mkdir\s+(?:-p\s+)?(.+?)\s*$", 0.92, _handle_mkdir),
        ("R_CAT_FILE", r"^cat\s+(\S+)\s*$", 0.85, _handle_cat),
        ("R_RM_FILE", r"^rm\s+(?:-rf\s+|-f\s+)?(\S+)\s*$", 0.85, _handle_rm),
        ("R_EMPTY", r"^\s*$", 1.00, lambda c, m, s: ""),
        ("R_EXIT", r"^(exit|logout)\s*$", 1.00, lambda c, m, s: "logout"),
    ]
    return [
        CommandRule(rid, re.compile(pat, re.IGNORECASE), score, fn)
        for rid, pat, score, fn in specs
    ]


def match_best_rule(cmd: str, rules: List[CommandRule], state: ShellState) -> Optional[RuleMatch]:
    best: Optional[RuleMatch] = None
    for r in rules:
        m = r.pattern.search(cmd)
        if m:
            if best is None or r.base_score > best.score:
                reply = r.handler(cmd, m, state)
                best = RuleMatch(rule_id=r.rule_id, score=r.base_score, reply=reply)
    return best
