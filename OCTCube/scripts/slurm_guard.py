#!/usr/bin/env python3
"""slurm_guard.py: submission guard for SLURM experiment launchers.

Before an experiment is (re)submitted it checks
  1. SLURM   - a job of yours with the same job name is pending/running        -> skip (exit 11)
  2. wandb   - a matching run is running                                       -> skip (exit 11)
               a matching run is finished (and has one of --wandb-metric)      -> skip (exit 10)
  3. files   - every --done-glob matches an existing file                      -> skip (exit 10)
A skipped task submits nothing and adds nothing to any count.

Resource caps are opt-in: you set them on the command line. No QOS or group limit is read. Without a GUARD_MAX_*
variable every task that is not finished or running is submitted, and SLURM queues whatever does not fit yet.
  GUARD_MAX_GPUS=N  GUARD_MAX_CPUS=N  GUARD_MAX_MEM=SIZE (e.g. 1500G)  GUARD_MAX_JOBS=N
      cap on the total of YOUR jobs in SLURM (all partitions, running + pending) plus the new job. Pending jobs
      that cannot start by themselves (DependencyNeverSatisfied, held, launch failed, bad constraints, invalid
      account/QOS) are not counted.
  GUARD_MAX_SUBMIT=N
      at most N new jobs from this command (one launcher run); jobs already in SLURM do not count.
  A task over a cap is HELD (exit 20); the launchers report it and go on with the next task.
  e.g.  GUARD_MAX_GPUS=8 bash <launcher> ...        GUARD_MAX_SUBMIT=5 bash <launcher> ...

Usage
  slurm_guard.py submit [guard options] -- sbatch <sbatch args...>   check, then run the sbatch command
  slurm_guard.py check  [guard options] --job-name N                 skip-check only (tasks run inline in one job)
  slurm_guard.py limits [--request gpu=1,cpu=16,mem=192G]            diagnostics: your jobs in SLURM, the caps set
                                                                    in the environment, decision for a request
Guard options
  --wandb-project P  --wandb-entity E  --wandb-regex R (on the run display name)
  --wandb-config k=v (repeatable, exact match)  --wandb-metric K (repeatable; a finished run counts only if its
  summary has a non-null value for one of them)  --wandb-running-only (finished wandb runs are ignored)
  --done-glob G (repeatable)  --job-name N  --print-jobid  --wandb-timeout S   (--qos is accepted and ignored)
Exit codes
  0 submitted / would submit / (check) should run    10 skipped: finished    11 skipped: queued or running
  20 held by a GUARD_MAX_* cap    30 guard error    40 sbatch failed
Environment
  GUARD=0 bypass everything        GUARD_FORCE=1 ignore the skip checks (caps still apply)
  GUARD_WANDB=0 no wandb check     GUARD_LIMIT=0 ignore the GUARD_MAX_* caps
  DRY_RUN=1 check only, print WOULD SUBMIT; the jobs a dry run would submit are added up, so caps act as for real
  GUARD_ON_LIMIT=hold|wait (default hold)   GUARD_POLL=300 (seconds between checks in wait mode)
  GUARD_RUN_ID  names "this command" for GUARD_MAX_SUBMIT and the DRY_RUN totals; the launchers set a new one per run
                (direct calls default to the process group)
  GUARD_WANDB_PYTHON  interpreter that can `import wandb`    WANDB_ENTITY  default wandb entity

Standard library only; runs on Python 3.6+. wandb is queried in a subprocess with an interpreter that can
import it, so the guard itself may run with the system python3.
"""
import getpass
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time

EXIT_OK = 0
EXIT_FINISHED = 10
EXIT_RUNNING = 11
EXIT_LIMIT = 20
EXIT_ERROR = 30
EXIT_SBATCH = 40

# SLURM job states that mean "this job is still in the system and will (or does) run"
SLURM_ACTIVE_STATES = {'PD', 'R', 'CF', 'CG', 'S', 'ST', 'RQ', 'RF', 'RH', 'RS', 'SI', 'SO', 'RD', 'RV', 'SE'}
WANDB_RUNNING_STATES = {'running', 'pending', 'preempting'}

WANDB_ENVS = ['retfound', 'octcube', 'vfm310', 'retfound_new', 'vfm']

FIX_WANDB = ('  fix: activate a conda env that has wandb (e.g. `conda activate retfound`) and be logged in '
             '(`wandb login`),\n'
             '       or point GUARD_WANDB_PYTHON=/path/to/env/bin/python at one,\n'
             '       or disable the wandb check with GUARD_WANDB=0 (SLURM job-name and file checks still run).')


class GuardError(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------------
def say(msg):
    sys.stderr.write(msg + '\n')
    sys.stderr.flush()


def note(msg):
    say('  guard: ' + msg)


def warn(msg):
    say('  guard WARNING: ' + msg)


def decision(job, what, reason=''):
    say('[guard] {}: {}{}'.format(job or '<no job name>', what, (' - ' + reason) if reason else ''))


def env_on(name, default='1'):
    return os.environ.get(name, default).strip().lower() not in ('0', 'false', 'no', 'off', '')


def env_true(name):
    return os.environ.get(name, '').strip().lower() in ('1', 'true', 'yes', 'on')


def scrub(text):
    """Remove anything that looks like an API key from text we forward."""
    return re.sub(r'\b[0-9a-fA-F]{40,}\b', '<redacted>', text or '')


def which(cmd):
    """shutil.which-like lookup that also finds extension-less scripts on Windows (local stub tests)."""
    if os.path.dirname(cmd):
        return cmd if os.path.isfile(cmd) else None
    exts = ['']
    if os.name == 'nt':
        exts += [e.lower() for e in os.environ.get('PATHEXT', '.EXE;.BAT;.CMD').split(';') if e]
    for d in os.environ.get('PATH', '').split(os.pathsep):
        if not d:
            continue
        for e in exts:
            p = os.path.join(d.strip('"'), cmd + e)
            if os.path.isfile(p) and (os.name == 'nt' or os.access(p, os.X_OK)):
                return p
    return None


def resolve_argv(argv):
    exe = which(argv[0])
    if exe is None:
        raise FileNotFoundError(argv[0])
    if os.name == 'nt' and not exe.lower().endswith(('.exe', '.com', '.bat', '.cmd')):
        bash = which('bash')
        if bash:
            return [bash, exe] + list(argv[1:])
    return [exe] + list(argv[1:])


def run_cmd(argv, timeout=120, stdin_text=None):
    """Run a command; returns (rc, stdout, stderr). rc 127 = not found, 124 = timeout."""
    try:
        full = resolve_argv(argv)
    except FileNotFoundError:
        return 127, '', '{}: command not found'.format(argv[0])
    try:
        p = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           input=stdin_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, '', '{}: timed out after {} s'.format(argv[0], timeout)
    except OSError as e:
        return 126, '', '{}: {}'.format(argv[0], e)
    return p.returncode, p.stdout or '', p.stderr or ''


def current_user():
    return os.environ.get('USER') or os.environ.get('LOGNAME') or getpass.getuser()


def fmt_mem(mb):
    if mb is None:
        return '?'
    if mb >= 1024:
        return '{:g}G'.format(round(mb / 1024.0, 1))
    return '{:g}M'.format(mb)


def fmt_val(res, v):
    return fmt_mem(v) if res == 'mem' else ('?' if v is None else '{:g}'.format(v))


# ---------------------------------------------------------------------------------------------------------------------
# sbatch command / script parsing
# ---------------------------------------------------------------------------------------------------------------------
SHORT_VALUE = {'A': 'account', 'a': 'array', 'b': 'begin', 'C': 'constraint', 'c': 'cpus-per-task',
               'D': 'chdir', 'd': 'dependency', 'e': 'error', 'F': 'nodefile', 'G': 'gpus', 'i': 'input',
               'J': 'job-name', 'L': 'licenses', 'M': 'clusters', 'm': 'distribution', 'N': 'nodes',
               'n': 'ntasks', 'o': 'output', 'p': 'partition', 'q': 'qos', 'S': 'core-spec', 't': 'time',
               'w': 'nodelist', 'x': 'exclude'}
SHORT_FLAG = {'H': 'hold', 'h': 'help', 'I': 'immediate', 'k': 'no-kill', 'O': 'overcommit', 'Q': 'quiet',
              's': 'oversubscribe', 'v': 'verbose', 'V': 'version', 'W': 'wait'}
LONG_FLAG = {'hold', 'help', 'usage', 'version', 'parsable', 'wait', 'requeue', 'no-requeue', 'overcommit',
             'quiet', 'verbose', 'test-only', 'contiguous', 'spread-job', 'use-min-nodes', 'ignore-pbs',
             'oversubscribe', 'exclusive', 'no-kill', 'get-user-env', 'propagate', 'reboot', 'immediate',
             'nice', 'x11', 'kill-on-invalid-dep-no-value'}
ALIASES = {'job_name': 'job-name', 'cpus_per_task': 'cpus-per-task', 'mem_per_cpu': 'mem-per-cpu',
           'ntasks_per_node': 'ntasks-per-node', 'gpus_per_node': 'gpus-per-node', 'gpus_per_task': 'gpus-per-task',
           'mem_per_gpu': 'mem-per-gpu', 'tasks-per-node': 'ntasks-per-node'}
OPTION_FAMILIES = [{'gpus', 'gres', 'gpus-per-node', 'gpus-per-task'}, {'mem', 'mem-per-cpu', 'mem-per-gpu'}]


def parse_options(tokens, stop_at_positional=True):
    """Parse sbatch-style options. Returns (list of (name, value), index of first positional token)."""
    opts = []
    i = 0
    n = len(tokens)
    while i < n:
        t = tokens[i]
        if t == '--':
            return opts, i + 1
        if t.startswith('--') and len(t) > 2:
            body = t[2:]
            if '=' in body:
                k, v = body.split('=', 1)
            elif body in LONG_FLAG:
                k, v = body, ''
            else:
                k = body
                v = tokens[i + 1] if i + 1 < n else ''
                i += 1
            opts.append((ALIASES.get(k, k), v))
        elif t.startswith('-') and len(t) > 1 and not t[1].isdigit():
            c = t[1]
            if c in SHORT_VALUE:
                if len(t) > 2:
                    v = t[2:]
                    if v.startswith('='):
                        v = v[1:]
                else:
                    v = tokens[i + 1] if i + 1 < n else ''
                    i += 1
                opts.append((SHORT_VALUE[c], v))
            else:
                opts.append((SHORT_FLAG.get(c, c), t[2:]))
        else:
            if stop_at_positional:
                return opts, i
        i += 1
    return opts, n


def parse_script_directives(path):
    """#SBATCH options of a batch script (sbatch stops at the first executable line)."""
    opts = []
    try:
        with open(path, 'r', errors='replace') as f:
            lines = f.read().splitlines()
    except (IOError, OSError):
        return opts
    for line in lines:
        s = line.strip().rstrip('\r')
        if not s:
            continue
        if s.startswith('#SBATCH'):
            rest = s[len('#SBATCH'):]
            try:
                toks = shlex.split(rest, comments=True)
            except ValueError:
                toks = rest.split()
            o, _ = parse_options(toks, stop_at_positional=False)
            opts.extend(o)
            continue
        if s.startswith('#'):
            continue
        break
    return opts


class SbatchCmd(object):
    def __init__(self, argv, quiet=False):
        if not argv:
            raise GuardError('no sbatch command given after --')
        self.argv = list(argv)
        cmd_opts, pos = parse_options(self.argv[1:])
        self.cmd_opts = cmd_opts
        rest = self.argv[1 + pos:]
        self.script = None
        self.script_args = []
        self.wrap = None
        for k, v in cmd_opts:
            if k == 'wrap':
                self.wrap = v
        if self.wrap is None and rest:
            self.script = rest[0]
            self.script_args = rest[1:]
        self.script_opts = []
        if self.script and os.path.isfile(self.script):
            self.script_opts = parse_script_directives(self.script)
        elif self.script and not quiet:
            warn('batch script {} not found (request taken from command-line options only)'.format(self.script))
        # command line overrides the script; an option family given on the command line (e.g. --gres) replaces the
        # script's options of the same family (e.g. #SBATCH --gpus), as they are alternative ways to say the same
        cmd_keys = set(k for k, _ in self.cmd_opts)
        drop = set()
        for fam in OPTION_FAMILIES:
            if cmd_keys & fam:
                drop |= fam
        merged = {}
        for k, v in self.script_opts:
            if k not in drop:
                merged[k] = v
        for k, v in self.cmd_opts:
            merged[k] = v
        self.opts = merged

    def get(self, *names):
        for n in names:
            if n in self.opts:
                return self.opts[n]
        return None

    @property
    def job_name(self):
        return self.get('job-name')

    @property
    def qos(self):
        return self.get('qos')


def first_int(s, default=None):
    m = re.match(r'\s*(\d+)', s or '')
    return int(m.group(1)) if m else default


def parse_mem_mb(s, default_unit='M'):
    """'96GB' -> 98304, '4000' -> 4000 (MB), '1.5T' -> ..., '200gb' -> 204800. None if unparsable."""
    if s is None:
        return None
    m = re.match(r'^\s*([0-9]*\.?[0-9]+)\s*([KkMmGgTtPp]?)[Bb]?\s*$', str(s))
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or default_unit).upper()
    mult = {'K': 1.0 / 1024, 'M': 1, 'G': 1024, 'T': 1024 * 1024, 'P': 1024 * 1024 * 1024}[unit]
    return val * mult


GPU_RE = re.compile(r'gpu(?:[:=]([A-Za-z][\w\-.]*))?(?:[:=](\d+))?')


def gpus_from_spec(spec):
    """'1' -> 1, 'b200:2' -> 2, 'gpu:2' -> 2, 'gpu:b200:2' -> 2, 'gpu' -> 1, 'gres/gpu=1,gres/gpu:b200=1' -> 1."""
    if spec is None:
        return None
    spec = str(spec).strip()
    if re.match(r'^\d+$', spec):
        return int(spec)
    m = re.match(r'^[A-Za-z][\w\-.]*:(\d+)$', spec)   # type:count  (--gpus=b200:2)
    if m and 'gpu' not in spec.split(':')[0]:
        return int(m.group(1))
    total_untyped = None
    total_typed = 0
    found = False
    for part in spec.split(','):
        part = part.strip()
        if 'gpu' not in part:
            continue
        mm = GPU_RE.search(part)
        if not mm:
            continue
        found = True
        typ, cnt = mm.group(1), mm.group(2)
        c = int(cnt) if cnt is not None else 1
        if typ:
            total_typed += c
        else:
            total_untyped = (total_untyped or 0) + c
    if not found:
        return 0
    return total_untyped if total_untyped is not None else total_typed


def compute_request(opts):
    """{'gpu', 'cpu', 'mem' (MB), 'notes'} from merged sbatch options."""
    notes = []
    nodes = first_int(opts.get('nodes'), 1)
    ntasks = first_int(opts.get('ntasks'))
    if ntasks is None:
        tpn = first_int(opts.get('ntasks-per-node'))
        ntasks = tpn * nodes if tpn else 1
    cpt = first_int(opts.get('cpus-per-task'), 1)
    cpu = ntasks * cpt
    gpu = 0
    if opts.get('gpus') is not None:
        gpu = gpus_from_spec(opts.get('gpus'))
    elif opts.get('gpus-per-node') is not None:
        gpu = gpus_from_spec(opts.get('gpus-per-node')) * nodes
    elif opts.get('gpus-per-task') is not None:
        gpu = gpus_from_spec(opts.get('gpus-per-task')) * ntasks
    elif opts.get('gres') is not None:
        gpu = gpus_from_spec(opts.get('gres')) * nodes
    mem = None
    if opts.get('mem') is not None:
        per_node = parse_mem_mb(opts.get('mem'))
        if per_node == 0:
            notes.append('--mem=0 (whole node) - memory not checked')
        elif per_node is not None:
            mem = per_node * nodes
    elif opts.get('mem-per-cpu') is not None:
        pc = parse_mem_mb(opts.get('mem-per-cpu'))
        if pc is not None:
            mem = pc * cpu
    elif opts.get('mem-per-gpu') is not None:
        pg = parse_mem_mb(opts.get('mem-per-gpu'))
        if pg is not None:
            mem = pg * gpu
    if mem is None and not notes:
        notes.append('no --mem/--mem-per-cpu given - memory not checked')
    return {'gpu': gpu, 'cpu': cpu, 'mem': mem, 'notes': notes}


def parse_request_string(s):
    req = {'gpu': 0, 'cpu': 0, 'mem': None, 'notes': []}
    for part in (s or '').split(','):
        if '=' not in part:
            continue
        k, v = part.split('=', 1)
        k = k.strip().lower()
        try:
            if k in ('gpu', 'gpus', 'gres/gpu'):
                req['gpu'] = int(v)
            elif k in ('cpu', 'cpus'):
                req['cpu'] = int(v)
        except ValueError:
            raise GuardError('--request {}={!r} is not an integer'.format(k, v))
        if k == 'mem':
            req['mem'] = parse_mem_mb(v)
            if req['mem'] is None:
                raise GuardError('--request mem={!r} is not a memory size such as 96G'.format(v))
    return req


# ---------------------------------------------------------------------------------------------------------------------
# SLURM: job-name check, TRES parsing
# ---------------------------------------------------------------------------------------------------------------------
def slurm_active_jobs(user):
    """[(jobid, state, name)] of the user's jobs in an active state. Raises GuardError."""
    rc, out, err = run_cmd(['squeue', '-h', '-u', user, '-o', '%i|%t|%300j'])
    if rc != 0:
        raise GuardError('squeue failed (rc {}): {}'.format(rc, err.strip()))
    jobs = []
    for line in out.splitlines():
        parts = line.split('|', 2)
        if len(parts) < 3:
            continue
        jid, st, name = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if st in SLURM_ACTIVE_STATES:
            jobs.append((jid, st, name))
    return jobs


def parse_tres(s):
    """'cpu=16,mem=192G,node=1,gres/gpu=1,gres/gpu:b200=1' -> {'cpu':16,'mem':196608.0,'gpu':1}."""
    res = {}
    untyped = None
    typed = 0
    typed_found = False
    for part in (s or '').split(','):
        if '=' not in part:
            continue
        k, v = part.split('=', 1)
        k = k.strip().lower()
        v = v.strip()
        if k == 'cpu':
            n = first_int(v)
            if n is not None:
                res['cpu'] = n
        elif k == 'mem':
            m = parse_mem_mb(v)
            if m is not None:
                res['mem'] = m
        elif k == 'gres/gpu':
            n = first_int(v)
            if n is not None:
                untyped = n
        elif k.startswith('gres/gpu:'):
            n = first_int(v)
            if n is not None:
                typed += n
                typed_found = True
    if untyped is not None:
        res['gpu'] = untyped
    elif typed_found:
        res['gpu'] = typed
    return res


# ---------------------------------------------------------------------------------------------------------------------
# resource caps: set by the user (GUARD_MAX_*), checked against the user's own jobs. No QOS / group limit is used.
# ---------------------------------------------------------------------------------------------------------------------
CAP_ENVS = (('gpu', 'GUARD_MAX_GPUS'), ('cpu', 'GUARD_MAX_CPUS'), ('mem', 'GUARD_MAX_MEM'),
            ('jobs', 'GUARD_MAX_JOBS'), ('submit', 'GUARD_MAX_SUBMIT'))
USAGE_CAPS = ('gpu', 'cpu', 'mem', 'jobs')
# pending reasons of jobs that cannot start by themselves: such jobs are not counted as usage
NEVER_START = {'dependencyneversatisfied', 'jobheldadmin', 'jobhelduser', 'launchfailedrequeuedheld',
               'badconstraints', 'invalidaccount', 'invalidqos'}


def norm_reason(r):
    return re.sub(r'[^a-z]', '', (r or '').lower())


def get_caps():
    """{'gpu', 'cpu', 'mem' (MB), 'jobs', 'submit'} for the GUARD_MAX_* variables that are set."""
    caps = {}
    for key, env in CAP_ENVS:
        v = os.environ.get(env, '').strip()
        if not v:
            continue
        if key == 'mem':
            m = parse_mem_mb(v, default_unit='G')
            if m is None or m < 0:
                raise GuardError('{}={!r} is not a memory size such as 1500G'.format(env, v))
            caps[key] = m
            continue
        try:
            caps[key] = int(v)
        except ValueError:
            raise GuardError('{}={!r} is not an integer'.format(env, v))
        if caps[key] < 0:
            raise GuardError('{}={!r} must not be negative'.format(env, v))
    return caps


def _fallback_rows(user, raw=None):
    cmd = ['squeue', '-h', '-r', '-u', user, '-t', 'PD,R,CF', '-o', '%i|%t|%C|%m|%b|%D']
    rc, out, err = run_cmd(cmd)
    if raw is not None:
        raw.append(('$ ' + ' '.join(shlex.quote(c) for c in cmd), rc, out, err))
    if rc != 0:
        return None, err.strip()
    rows = {}
    for line in out.splitlines():
        p = line.split('|')
        if len(p) < 5:
            continue
        jid, st = p[0].strip(), p[1].strip()
        nodes = first_int(p[5], 1) if len(p) > 5 else 1
        cpu = first_int(p[2], 0)
        mem_node = parse_mem_mb(p[3].strip()) if p[3].strip() else None
        gres = p[4].strip()
        gpu = 0 if gres in ('', 'N/A', '(null)') else (gpus_from_spec(gres.replace('gres:', 'gres/')) or 0) * nodes
        rows[jid] = (st, {'cpu': cpu, 'mem': (mem_node * nodes) if mem_node is not None else 0, 'gpu': gpu})
    return rows, ''


def user_usage(user, raw=None):
    """Resources of the user's own jobs in SLURM (all partitions and QOS, array tasks expanded), running or pending.
    Pending jobs that cannot start by themselves are listed in 'ignored' and not counted."""
    usage = {'gpu': 0, 'cpu': 0, 'mem': 0.0, 'jobs': 0, 'source': 'tres-alloc', 'warnings': [], 'ignored': []}
    cmd = ['squeue', '-h', '-r', '-u', user, '-t', 'PD,R,CF', '-O', 'JobID:30,StateCompact:6,tres-alloc:300']
    rc, out, err = run_cmd(cmd)
    if raw is not None:
        raw.append(('$ ' + ' '.join(shlex.quote(c) for c in cmd), rc, out, err))
    if rc == 127:
        raise GuardError('squeue not found')
    rows = {}
    missing = []
    if rc == 0:
        for line in out.splitlines():
            t = line.split(None, 2)
            if len(t) < 2:
                continue
            jid, st = t[0], t[1]
            tres = t[2].strip() if len(t) > 2 else ''
            parsed = parse_tres(tres) if tres and tres not in ('(null)', 'N/A') else {}
            if not parsed:
                missing.append(jid)
            rows[jid] = (st, parsed)
    if rc != 0 or missing:
        fb, fb_err = _fallback_rows(user, raw)
        if fb is None:
            if rc != 0:
                raise GuardError('squeue usage query failed: {} / fallback: {}'.format(err.strip(), fb_err))
            usage['warnings'].append('{} job(s) without TRES info counted as 0 (fallback squeue failed: {})'.format(
                len(missing), fb_err))
        else:
            if rc != 0:
                usage['source'] = 'fallback %C/%m/%b (tres-alloc unavailable: {})'.format(err.strip()[:80])
                rows = fb
            else:
                usage['source'] = 'tres-alloc + fallback for {} job(s) with empty tres-alloc'.format(len(missing))
                for jid in missing:
                    if jid in fb:
                        rows[jid] = fb[jid]
            usage['warnings'].append('fallback memory figure is %m x nodes (may be per-CPU for --mem-per-cpu jobs)')
    reasons = {}
    if any(st == 'PD' for st, _ in rows.values()):
        cmd = ['squeue', '-h', '-r', '-u', user, '-t', 'PD', '-o', '%i|%r']
        rc, out, err = run_cmd(cmd)
        if raw is not None:
            raw.append(('$ ' + ' '.join(shlex.quote(c) for c in cmd), rc, out, err))
        if rc == 0:
            for line in out.splitlines():
                p = line.split('|', 1)
                if len(p) == 2:
                    reasons[p[0].strip()] = p[1].strip()
        else:
            usage['warnings'].append('pending reasons not available ({}): every pending job is counted'.format(
                err.strip()[:80]))
    for jid in sorted(rows):
        st, res = rows[jid]
        if st == 'PD' and norm_reason(reasons.get(jid)) in NEVER_START:
            usage['ignored'].append('{} ({})'.format(jid, reasons.get(jid)))
            continue
        usage['jobs'] += 1
        for k in ('gpu', 'cpu', 'mem'):
            usage[k] += res.get(k) or 0
    return usage


def empty_usage():
    return {'gpu': 0, 'cpu': 0, 'mem': 0.0, 'jobs': 0, 'source': 'none', 'warnings': [], 'ignored': []}


# per-command ledger: jobs submitted by this command (GUARD_MAX_SUBMIT) and jobs a DRY_RUN would submit (so the caps
# act in a dry run as they would for real). "This command" = the launcher's process group (bash gives every command
# typed at the prompt its own group), or GUARD_RUN_ID.
def ledger_path():
    rid = os.environ.get('GUARD_RUN_ID', '').strip()
    if not rid:
        try:
            pid = os.getpgrp()
        except AttributeError:          # Windows (local tests)
            pid = os.getppid()
        rid = str(pid)
        try:
            with open('/proc/{}/stat'.format(pid)) as f:
                rid += '-' + f.read().rsplit(')', 1)[1].split()[19]   # start time: a reused pid gets a new file
        except (IOError, OSError, IndexError):
            pass
    user = re.sub(r'[^\w.-]', '_', current_user())
    return os.path.join(tempfile.gettempdir(), 'slurm_guard_{}_{}.json'.format(user, re.sub(r'[^\w.-]', '_', rid)))


def ledger_read(path):
    d = {}
    if path:
        try:
            with open(path) as f:
                d = json.load(f)
        except (IOError, OSError, ValueError):
            d = {}
    if not isinstance(d, dict):
        d = {}
    d.setdefault('submitted', 0)
    d.setdefault('dry', {'gpu': 0, 'cpu': 0, 'mem': 0.0, 'jobs': 0})
    return d


def ledger_add(path, req, dry):
    d = ledger_read(path)
    d['submitted'] += 1
    if dry:
        for k in ('gpu', 'cpu', 'mem'):
            d['dry'][k] = d['dry'].get(k, 0) + (req.get(k) or 0)
        d['dry']['jobs'] = d['dry'].get('jobs', 0) + 1
    try:
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(d, f)
        os.replace(tmp, path)
    except (IOError, OSError) as e:
        note('cannot write {}: {} (GUARD_MAX_SUBMIT / DRY_RUN totals may be too low)'.format(path, e))
    pattern = os.path.join(os.path.dirname(path), 'slurm_guard_{}_*.json'.format(re.sub(r'[^\w.-]', '_',
                                                                                        current_user())))
    for old in glob.glob(pattern):      # tidy up the files of earlier commands (older than 2 days)
        try:
            if time.time() - os.path.getmtime(old) > 2 * 86400:
                os.remove(old)
        except OSError:
            pass


def evaluate_caps(req, usage, caps, led, dry):
    """Returns (violations, never_fits, checks) where checks is a list of human-readable 'a + b <= c' lines."""
    viol = []
    never = []
    checks = []
    pend = led['dry'] if dry else {}
    for res, env in CAP_ENVS:
        if res not in caps or res not in USAGE_CAPS:
            continue
        cap = caps[res]
        r = 1 if res == 'jobs' else (req.get(res) or 0)
        used = usage[res]
        more = pend.get(res) or 0
        ok = used + more + r <= cap + 1e-9
        line = 'your {} ({}): {} in SLURM{} + {} new {} {}'.format(
            res, env, fmt_val(res, used), ' + {} this DRY_RUN would submit'.format(fmt_val(res, more)) if more else '',
            fmt_val(res, r), '<=' if ok else '>', fmt_val(res, cap))
        checks.append(line)
        if not ok:
            viol.append(line)
            if r > cap:
                never.append(line)
    if 'submit' in caps:
        n = led['submitted']
        ok = n + 1 <= caps['submit']
        line = 'jobs {} by this command (GUARD_MAX_SUBMIT): {} + 1 {} {}'.format(
            'it would submit' if dry else 'submitted', n, '<=' if ok else '>', caps['submit'])
        checks.append(line)
        if not ok:
            viol.append(line)
            never.append(line)          # waiting cannot free this one
    return viol, never, checks


# ---------------------------------------------------------------------------------------------------------------------
# wandb
# ---------------------------------------------------------------------------------------------------------------------
WANDB_CHILD = r'''
import json, math, sys
a = json.loads(sys.stdin.read())
try:
    import wandb
except Exception as e:
    sys.stderr.write("cannot import wandb: %s\n" % e); sys.exit(3)
try:
    api = wandb.Api(timeout=a["timeout"])
    entity = a.get("entity") or api.default_entity
    path = ("%s/%s" % (entity, a["project"])) if entity else a["project"]
    try:
        runs = api.runs(path, filters=a["filters"], per_page=200, lazy=False)
    except TypeError:
        runs = api.runs(path, filters=a["filters"], per_page=200)
    out = []
    for r in runs:
        try:
            summ = r.summary
        except Exception:
            summ = {}
        s = {}
        for k in a["metrics"]:
            try:
                v = summ.get(k)
            except Exception:
                v = None
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                v = None
            if v is not None and not isinstance(v, (int, float, str, bool)):
                v = str(v)
            s[k] = v
        try:
            cfg_all = r.config or {}
        except Exception:
            cfg_all = {}
        cfg = {}
        for k in a["config_keys"]:
            v = cfg_all.get(k)
            if isinstance(v, dict) and "value" in v:
                v = v["value"]
            cfg[k] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
        out.append({"name": r.name, "state": r.state, "created_at": str(getattr(r, "created_at", "")),
                    "config": cfg, "summary": s})
    sys.stdout.write("__GUARD_JSON__" + json.dumps(out) + "\n")
except Exception as e:
    msg = "%s: %s" % (type(e).__name__, e)
    sys.stderr.write(msg[:2000] + "\n"); sys.exit(4)
'''


def wandb_python_candidates():
    """Interpreters to try, in order: $GUARD_WANDB_PYTHON, this python, python/python3 on PATH, conda envs."""
    cands = []
    if os.environ.get('GUARD_WANDB_PYTHON'):
        cands.append(os.environ['GUARD_WANDB_PYTHON'])
    cands.append(sys.executable)
    for n in ('python', 'python3'):
        p = which(n)
        if p:
            cands.append(p)
    home = os.path.expanduser('~')
    cands += sorted(glob.glob(os.path.join(home, '.conda', 'envs', '*', 'bin', 'python')))
    user = current_user()
    for env in WANDB_ENVS:
        cands.append('/blue/ruogu.fang/{}/.conda/envs/{}/bin/python'.format(user, env))
    out = []
    for c in cands:
        if c and c not in out and (os.path.isfile(c) or which(c)):
            out.append(c)
    return out


def typed_value(v):
    if v in ('true', 'True'):
        return True
    if v in ('false', 'False'):
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def cfg_equal(actual, want):
    if actual is None:
        return want in ('None', 'null', '')
    if isinstance(actual, bool):
        return str(actual).lower() == want.lower()
    if isinstance(actual, (int, float)):
        try:
            return float(want) == float(actual)
        except ValueError:
            return False
    return str(actual) == want


def wandb_fetch(a):
    """List of run dicts that pass the server-side filter (or the fixture file)."""
    cfg = a.wandb_config
    fixture = os.environ.get('GUARD_WANDB_FIXTURE')
    if fixture:
        runs = []
        try:
            with open(fixture, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        runs.append(json.loads(line))
        except (IOError, OSError, ValueError) as e:
            raise GuardError('cannot read GUARD_WANDB_FIXTURE {}: {}'.format(fixture, e))
        return runs, 'fixture ' + os.path.basename(fixture)
    conds = []
    if a.wandb_regex:
        conds.append({'display_name': {'$regex': a.wandb_regex}})
    for k, v in cfg:
        conds.append({'config.' + k: typed_value(v)})
    conds.append({'state': {'$in': sorted(WANDB_RUNNING_STATES | {'finished'})}})
    payload = {'timeout': a.wandb_timeout, 'project': a.wandb_project,
               'entity': a.wandb_entity or os.environ.get('WANDB_ENTITY') or None,
               'filters': {'$and': conds}, 'metrics': a.wandb_metric or [], 'config_keys': [k for k, _ in cfg]}
    tried = []
    for py in wandb_python_candidates():
        rc, out, err = run_cmd([py, '-c', WANDB_CHILD], timeout=max(120, 4 * a.wandb_timeout),
                               stdin_text=json.dumps(payload))
        if rc not in (0, 4, 124):   # 3 = cannot import wandb; other = unusable interpreter: try the next one
            tried.append('{} (rc {})'.format(py, rc))
            continue
        if rc != 0:
            lines = [ln for ln in scrub(err).splitlines() if ln.strip()]
            raise GuardError('wandb query failed with {} (rc {}): {}\n{}'.format(
                py, rc, ' | '.join(lines[-3:]) or 'no message', FIX_WANDB))
        for line in out.splitlines():
            if line.startswith('__GUARD_JSON__'):
                return json.loads(line[len('__GUARD_JSON__'):]), 'wandb api via ' + py
        raise GuardError('wandb query with {} returned no result.\n{}'.format(py, FIX_WANDB))
    raise GuardError('wandb check requested but no python interpreter with wandb was found (tried: {}).\n{}'.format(
        ', '.join(tried) or 'none', FIX_WANDB))


def wandb_classify(runs, a):
    """(running_runs, finished_runs) among the runs that match regex / config / metric."""
    rx = re.compile(a.wandb_regex) if a.wandb_regex else None
    running, finished = [], []
    for r in runs:
        name = r.get('name') or ''
        if rx and not rx.search(name):
            continue
        conf = r.get('config') or {}
        if any(not cfg_equal(conf.get(k), v) for k, v in a.wandb_config):
            continue
        st = (r.get('state') or '').lower()
        if st in WANDB_RUNNING_STATES:
            running.append(r)
        elif st == 'finished' and not a.wandb_running_only:
            if a.wandb_metric:
                s = r.get('summary') or {}
                vals = [s.get(k) for k in a.wandb_metric]
                if all(v is None or (isinstance(v, str) and v.lower() in ('nan', 'none', 'null', '')) for v in vals):
                    continue
            finished.append(r)
    return running, finished


# ---------------------------------------------------------------------------------------------------------------------
# the skip checks (shared by submit and check)
# ---------------------------------------------------------------------------------------------------------------------
def skip_checks(a, job, dry, slurm_ok):
    """Returns None (go on) or (exit_code, reason, jobid_or_None)."""
    if env_true('GUARD_FORCE'):
        note('GUARD_FORCE=1: skip checks disabled')
        return None
    # 1. SLURM job name
    if job and slurm_ok:
        for jid, st, name in slurm_active_jobs(current_user()):
            if name == job:
                return EXIT_RUNNING, 'queued/running in SLURM (job {}, state {})'.format(jid, st), jid
    # 2. wandb
    want_wandb = bool(a.wandb_project) and bool(a.wandb_regex or a.wandb_config)
    if want_wandb and env_on('GUARD_WANDB'):
        runs, src = wandb_fetch(a)
        running, finished = wandb_classify(runs, a)
        if running:
            r = running[-1]
            return EXIT_RUNNING, 'running on wandb ({}: {} "{}", created {})'.format(
                a.wandb_project, r.get('state'), r.get('name'), r.get('created_at', '')), None
        if finished:
            r = sorted(finished, key=lambda x: x.get('created_at') or '')[-1]
            mv = ''
            if a.wandb_metric:
                s = r.get('summary') or {}
                for k in a.wandb_metric:
                    if s.get(k) is not None:
                        mv = ', {}={}'.format(k, s.get(k))
                        break
            return EXIT_FINISHED, 'finished on wandb ({}: "{}", created {}{}{})'.format(
                a.wandb_project, r.get('name'), r.get('created_at', ''), mv,
                '' if len(finished) == 1 else ', {} finished runs'.format(len(finished))), None
        note('wandb: no running/finished match in {} ({}; {} candidate run(s) from the filter)'.format(
            a.wandb_project, src, len(runs)))
    elif want_wandb:
        note('GUARD_WANDB=0: wandb check disabled')
    # 3. files
    if a.done_glob:
        hits = []
        for g in a.done_glob:
            m = sorted(glob.glob(os.path.expanduser(os.path.expandvars(g))))
            if not m:
                hits = None
                break
            hits.append(m[-1])
        if hits:
            return EXIT_FINISHED, 'finished (file exists: {})'.format(', '.join(hits)), None
    return None


# ---------------------------------------------------------------------------------------------------------------------
# sub-commands
# ---------------------------------------------------------------------------------------------------------------------
def emit_jobid(a, jid):
    if a.print_jobid:
        sys.stdout.write((jid or '') + '\n')
        sys.stdout.flush()


def parse_jobid(text):
    for line in (text or '').splitlines():
        m = re.search(r'Submitted batch job (\d+)', line)
        if m:
            return m.group(1)
        m = re.match(r'^\s*(\d+)(;\S+)?\s*$', line)
        if m:
            return m.group(1)
    return ''


def cmd_submit(a, sb_argv):
    dry = env_true('DRY_RUN')
    if not sb_argv:
        raise GuardError('usage: slurm_guard.py submit [options] -- sbatch <args...>')
    if not env_on('GUARD'):
        job = a.job_name or SbatchCmd(sb_argv, quiet=True).job_name or ''
        return run_sbatch(a, sb_argv, job, dry, 'GUARD=0 (all checks bypassed)')
    sb = SbatchCmd(sb_argv)
    job = a.job_name or sb.job_name
    if not job:
        warn('no job name (--job-name / -J / #SBATCH --job-name): the SLURM duplicate check cannot run')
    slurm_ok = which('squeue') is not None
    if not slurm_ok:
        if dry:
            note('squeue not found: SLURM checks (job name, your jobs for the caps) were NOT evaluated (DRY_RUN)')
        else:
            raise GuardError('squeue not found on PATH: cannot check SLURM (run on a login node, or GUARD=0)')
    sk = skip_checks(a, job, dry, slurm_ok)
    if sk is not None:
        code, reason, jid = sk
        decision(job, 'SKIP', reason)
        emit_jobid(a, jid if code == EXIT_RUNNING else '')
        return code
    # caps (only those the user set)
    caps = get_caps() if env_on('GUARD_LIMIT') else {}
    limit_info = ''
    req = None
    led_path = None
    if caps:
        req = compute_request(sb.opts)
        for n in req['notes']:
            note(n)
        mode = os.environ.get('GUARD_ON_LIMIT', 'hold').strip().lower()
        if mode == 'stop':
            mode = 'hold'
        if mode not in ('hold', 'wait'):
            raise GuardError('GUARD_ON_LIMIT must be hold or wait (got {!r}); to submit without a cap leave the '
                             'GUARD_MAX_* variables unset'.format(mode))
        poll = 300
        if mode == 'wait':
            try:
                poll = int(float(os.environ.get('GUARD_POLL', '300')))
            except ValueError:
                raise GuardError('GUARD_POLL={!r} is not a number of seconds'.format(os.environ.get('GUARD_POLL')))
        led_path = ledger_path()
        req_s = 'request gpu={} cpu={} mem={}'.format(req['gpu'], req['cpu'], fmt_mem(req['mem']))
        waited = 0
        while True:
            usage = empty_usage()
            if any(k in caps for k in USAGE_CAPS):
                if slurm_ok:
                    usage = user_usage(current_user())
                else:
                    usage['warnings'].append('squeue not found: your jobs in SLURM counted as 0 (DRY_RUN)')
            for w in usage['warnings']:
                note(w)
            viol, never, checks = evaluate_caps(req, usage, caps, ledger_read(led_path), dry)
            if viol and usage['ignored']:
                note('not counted (pending, cannot start by themselves): ' + ', '.join(usage['ignored']))
            if not viol:
                limit_info = '{}; {}'.format(req_s, '; '.join(checks))
                break
            if mode == 'wait' and not never and not dry:
                note('cap reached ({}); waiting {} s (waited {} s so far, GUARD_ON_LIMIT=wait)'.format(
                    '; '.join(viol), poll, waited))
                time.sleep(poll)
                waited += poll
                if job:   # the job may have been submitted by someone else meanwhile
                    for jid, st, name in slurm_active_jobs(current_user()):
                        if name == job and not env_true('GUARD_FORCE'):
                            decision(job, 'SKIP', 'queued/running in SLURM (job {}, state {})'.format(jid, st))
                            emit_jobid(a, jid)
                            return EXIT_RUNNING
                continue
            extra = ''
            if any(v.startswith('your ') for v in never):
                extra = ' (the request alone is over the cap, it can never fit)'
            elif mode == 'wait' and dry and not never:
                extra = ' (DRY_RUN: would wait)'
            decision(job, 'HELD by cap', '{}: {}{}'.format(req_s, '; '.join(viol), extra))
            emit_jobid(a, '')
            return EXIT_LIMIT
    rc = run_sbatch(a, sb_argv, job, dry, limit_info)
    if rc == EXIT_OK and caps:
        ledger_add(led_path, req, dry)
    return rc


def run_sbatch(a, sb_argv, job, dry, info):
    cmd_s = ' '.join(shlex.quote(c) for c in sb_argv)
    if dry:
        decision(job, 'WOULD SUBMIT (DRY_RUN)', '{}{}'.format(info + ' | ' if info else '', cmd_s))
        emit_jobid(a, 'DRYRUN')
        return EXIT_OK
    rc, out, err = run_cmd(sb_argv, timeout=600)
    if err:
        sys.stderr.write(err)
    if rc != 0:
        decision(job, 'SBATCH FAILED', 'rc {}: {}'.format(rc, cmd_s))
        if not a.print_jobid:
            sys.stdout.write(out)
        else:
            emit_jobid(a, '')
        return EXIT_SBATCH
    jid = parse_jobid(out)
    if a.print_jobid:
        emit_jobid(a, jid)
    else:
        sys.stdout.write(out)
        sys.stdout.flush()
    decision(job, 'SUBMITTED job {}'.format(jid or '?'), info)
    return EXIT_OK


def cmd_check(a):
    job = a.job_name
    if not job:
        raise GuardError('check needs --job-name')
    if not env_on('GUARD'):
        decision(job, 'RUN', 'GUARD=0')
        return EXIT_OK
    slurm_ok = which('squeue') is not None
    if not slurm_ok:
        if env_true('DRY_RUN'):
            note('squeue not found: SLURM job-name check NOT evaluated (DRY_RUN)')
        else:
            raise GuardError('squeue not found on PATH: cannot check SLURM (GUARD=0 to bypass)')
    sk = skip_checks(a, job, env_true('DRY_RUN'), slurm_ok)
    if sk is not None:
        code, reason, jid = sk
        decision(job, 'SKIP', reason)
        emit_jobid(a, jid if code == EXIT_RUNNING else '')
        return code
    decision(job, 'RUN', 'not finished, not running')
    return EXIT_OK


def cmd_limits(a):
    if a.qos:
        note('--qos is ignored: QOS and group limits are not used; set GUARD_MAX_* caps instead')
    user = current_user()
    raw = []
    usage = None
    err = None
    try:
        usage = user_usage(user, raw)
    except GuardError as e:
        err = str(e)
    print('==== raw command output ====')
    for cmd, rc, out, e in raw:
        print(cmd)
        print('  rc={}'.format(rc))
        lines = out.splitlines()
        for ln in lines[:200]:
            print('  | ' + ln)
        if len(lines) > 200:
            print('  | ... ({} more lines)'.format(len(lines) - 200))
        if e.strip():
            print('  stderr: ' + e.strip())
    print('==== your jobs in SLURM ({}, all partitions, running + pending) ===='.format(user))
    if usage is None:
        print('  ERROR ' + (err or ''))
        return EXIT_ERROR
    print('  source: ' + usage['source'])
    for w in usage['warnings']:
        print('  warning: ' + w)
    print('  counted: {} job(s), gpu={} cpu={} mem={}'.format(usage['jobs'], usage['gpu'], usage['cpu'],
                                                             fmt_mem(usage['mem'])))
    if usage['ignored']:
        print('  not counted (pending, cannot start by themselves): ' + ', '.join(usage['ignored']))
    caps = get_caps() if env_on('GUARD_LIMIT') else {}
    print('==== caps set in the environment ====')
    if not caps:
        print('  none: every task that is not finished or running is submitted (SLURM queues what does not fit)')
        print('  to cap, put e.g. GUARD_MAX_GPUS=8 in front of the command (also GUARD_MAX_CPUS, GUARD_MAX_MEM=1500G,')
        print('  GUARD_MAX_JOBS, GUARD_MAX_SUBMIT)')
        return EXIT_OK
    for res, env in CAP_ENVS:
        if res in caps:
            print('  {}={}'.format(env, fmt_val(res, caps[res])))
    req = parse_request_string(a.request) if a.request else {'gpu': 0, 'cpu': 0, 'mem': None}
    viol, never, checks = evaluate_caps(req, usage, caps, ledger_read(None), False)
    print('==== decision for request gpu={} cpu={} mem={} ===='.format(req['gpu'], req['cpu'], fmt_mem(req['mem'])))
    for c in checks:
        print('  ' + c)
    if viol:
        print('WOULD HOLD: ' + '; '.join(viol) + (' (never fits)' if never else ''))
        return EXIT_LIMIT
    print('FITS: would submit')
    return EXIT_OK


# ---------------------------------------------------------------------------------------------------------------------
def build_parser():
    import argparse
    p = argparse.ArgumentParser(prog='slurm_guard.py', description=__doc__.split('\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('command', choices=['submit', 'check', 'limits'])
    p.add_argument('--wandb-project')
    p.add_argument('--wandb-entity')
    p.add_argument('--wandb-regex')
    p.add_argument('--wandb-config', action='append', default=[])
    p.add_argument('--wandb-metric', action='append', default=[])
    p.add_argument('--wandb-running-only', action='store_true')
    p.add_argument('--wandb-timeout', type=int, default=60)
    p.add_argument('--done-glob', action='append', default=[])
    p.add_argument('--job-name')
    p.add_argument('--qos')
    p.add_argument('--request')
    p.add_argument('--print-jobid', action='store_true')
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    sb_argv = []
    if '--' in argv:
        i = argv.index('--')
        argv, sb_argv = argv[:i], argv[i + 1:]
    a = build_parser().parse_args(argv)
    cfg = []
    for kv in a.wandb_config:
        if '=' not in kv:
            say('[guard] {}: ERROR - --wandb-config expects key=value (got {!r})'.format(a.job_name or '', kv))
            return EXIT_ERROR
        k, v = kv.split('=', 1)
        cfg.append((k, v))
    a.wandb_config = cfg
    if a.wandb_regex:
        try:
            re.compile(a.wandb_regex)
        except re.error as e:
            say('[guard] {}: ERROR - invalid --wandb-regex: {}'.format(a.job_name or '', e))
            return EXIT_ERROR
    try:
        if a.command == 'submit':
            return cmd_submit(a, sb_argv)
        if a.command == 'check':
            return cmd_check(a)
        return cmd_limits(a)
    except GuardError as e:
        job = a.job_name
        if not job and sb_argv:
            try:
                job = SbatchCmd(sb_argv, quiet=True).job_name
            except Exception:
                job = None
        decision(job, 'ERROR (nothing submitted)', str(e))
        if a.print_jobid:
            sys.stdout.write('\n')
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
