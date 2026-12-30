"""Keep a record of exactly what ran, and seal the data that it made.

Three things, which all switch on with recorder.start (run_magno.py
does that) and do nothing otherwise:

1. Seeds. Every experiment script is loaded with the random number
   generators seeded from one session seed, and every run of an
   experiment starts from its own seed. So the random patterns and the
   order of the tests can be made again from the numbers stored with
   the data.

2. Sources. When an experiment starts, the experiment script, the
   holocore modules, the run script and the config files are hashed.
   Any version that was not seen before is copied into

       <data folder>/provenance/objects

   under the name of its hash, so every version that ever ran is kept
   without anybody having to commit it. The data file holds the list
   of hashes (and the text of the experiment script itself), which is
   enough to rebuild the code as it was:

       python -m holocore.provenance restore data/.../trial.h5 old_code

3. Seals. When an experiment ends (or is aborted), the data file and
   the video are hashed, and a seal, a small json file, is written next
   to them and added as one line to

       <data folder>/provenance/ledger.jsonl

   Each line holds the hash of the line before it, so that changing,
   removing or reordering a trial later breaks the chain:

       python -m holocore.provenance verify data/.../trial.h5
       python -m holocore.provenance ledger

   A seal shows that the files are the ones that were written when the
   experiment ended. It is only as safe as the place the ledger is
   kept, so give an archive folder that the people running experiments
   cannot change: the files and the ledger lines are copied there too.

4. A database. Every sealed run is also a row in

       <data folder>/provenance/runs.sqlite

   with who ran it, when, on which computer, the configuration (the
   options of the run script, the tracking parameters and what was
   typed into the video display) and the hash of the experiment
   script, which is its name in the store of sources:

       python -m holocore.provenance query --user ana --since 2026-12-01
       python -m holocore.provenance query --config tracking.experiment_parameters.genotype=CS
       python -m holocore.provenance cat 6f0d5beffb02

   The database is an index. It can be made again from ledgers at any
   time, also from those of several rigs into one:

       python -m holocore.provenance db-import Z:/lab_archive/ledger-RIG1.jsonl --database lab.sqlite
"""
import configparser
import getpass
import hashlib
import json
import os
import platform
import random
import shutil
import sqlite3
import subprocess
import sys
import threading
import time

import numpy as np

FORMAT = 'holocube-seal-1'
ZERO = '0' * 64

# time.time can be coarse on Windows (about 16 ms), so the times of
# frames and events come from the performance counter, set to the wall
# clock once
_wall0 = time.time()
_perf0 = time.perf_counter()


def clock():
    """Seconds since the epoch, like time.time, but with fine steps."""
    return _wall0 + (time.perf_counter() - _perf0)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        while True:
            block = file.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def canonical(obj):
    """The bytes of an object as json, the same every time."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True).encode('ascii')


def derive_seed(seed, *labels):
    """A 32 bit seed that depends on a seed and on some labels."""
    text = repr((int(seed),) + tuple(str(label) for label in labels))
    return int(sha256_bytes(text.encode('utf-8'))[:8], 16)


def seed_everything(seed):
    """Seed the generators that experiment scripts draw from."""
    np.random.seed(int(seed))
    random.seed(int(seed))


def seal_hash(seal):
    """The hash of a seal, over everything but the hash itself."""
    body = {key: val for key, val in seal.items() if key != 'seal_sha256'}
    return sha256_bytes(canonical(body))


class ObjectStore():
    """Files kept under the name of their hash, each version once."""

    def __init__(self, root):
        self.root = root
        self.index_fn = os.path.join(root, 'index.jsonl')

    def path(self, sha):
        return os.path.join(self.root, sha[:2], sha)

    def put(self, data, name=''):
        sha = sha256_bytes(data)
        path = self.path(sha)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            temp = path + '.part'
            with open(temp, 'wb') as file:
                file.write(data)
            os.replace(temp, path)
            try:
                os.chmod(path, 0o444)
            except OSError:
                pass
            with open(self.index_fn, 'a', encoding='utf-8') as file:
                file.write(json.dumps({'sha256': sha, 'bytes': len(data), 'name': name,
                                       'first_seen': time.strftime('%Y-%m-%dT%H:%M:%S%z')}) + '\n')
        return sha

    def find(self, prefix):
        """The full hash of the one stored file whose hash starts like this."""
        prefix = prefix.lower()
        folder = os.path.join(self.root, prefix[:2])
        names = [name for name in (os.listdir(folder) if os.path.isdir(folder) else [])
                 if name.startswith(prefix) and not name.endswith('.part')]
        if len(names) != 1:
            raise KeyError(f"{len(names)} stored files start with {prefix}")
        return names[0]

    def get(self, sha):
        with open(self.path(sha), 'rb') as file:
            data = file.read()
        if sha256_bytes(data) != sha:
            raise ValueError(f"the stored copy of {sha} has been changed")
        return data


def last_line(path):
    """The last line of a text file that is not empty, or None."""
    if not os.path.exists(path):
        return None
    last = None
    with open(path, 'r', encoding='utf-8') as file:
        for line in file:
            if line.strip():
                last = line
    return last


class Recorder():
    """Seeds, source snapshots and seals for the experiments of a session.

    There is one of these, holocore.provenance.recorder (hc.recorder).
    Until start is called it does nothing, so holocore runs as before.
    """

    def __init__(self):
        self.active = False
        self.root = None
        self.archive = None
        # the sender of ledger lines to a place online (holocore.ledger_online)
        self.online = None
        self.session_seed = None
        self.extra_sources = []
        self.config = {}
        self.database = None
        self.run_counts = {}
        self.load_seeds = {}
        self.run = None
        self.replay = None
        self.last_seal = None
        self.threads = []
        self.lock = threading.Lock()
        self.git = {}

    # ---------------------------------------------------------- setup
    def start(self, root='data', seed=None, archive=None, sources=(), database=None):
        """Switch on the recording.

        Parameters
        ----------
        root : str, default='data'
            The data folder. The store of sources and the ledger go into
            its folder provenance.
        seed : int, default=None
            The session seed. By default a new one from the system.
        archive : str, default=None
            A second folder, ideally one that only the head of the lab
            can change, that gets a copy of every sealed file and of
            every ledger line.
        sources : list of str
            More files to keep with each run, like the run script and
            the viewport config file.
        database : str, default=None
            The sqlite file that gets a row for every sealed run, by
            default runs.sqlite in the folder provenance of root.
        """
        self.root = os.path.abspath(root)
        self.prov_dir = os.path.join(self.root, 'provenance')
        os.makedirs(self.prov_dir, exist_ok=True)
        self.store = ObjectStore(os.path.join(self.prov_dir, 'objects'))
        self.ledger_fn = os.path.join(self.prov_dir, 'ledger.jsonl')
        self.database = os.path.abspath(database) if database else os.path.join(self.prov_dir, 'runs.sqlite')
        self.archive = os.path.abspath(archive) if archive else None
        if seed is None:
            seed = int.from_bytes(os.urandom(4), 'little')
        self.session_seed = int(seed)
        self.extra_sources = [os.path.abspath(fn) for fn in sources]
        self.package_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_dir = os.path.dirname(self.package_dir)
        self.git = self.git_state()
        self.active = True
        print(f"provenance  - session seed {self.session_seed}, ledger {self.ledger_fn}")

    def add_source(self, fn):
        """Keep one more file with each run."""
        fn = os.path.abspath(fn)
        if fn not in self.extra_sources:
            self.extra_sources.append(fn)

    def add_config(self, name, value):
        """Keep a part of the configuration with each run.

        Parameters
        ----------
        name : str
            The name of this part, like 'run' or 'tracking'.
        value : dict, str or function
            A dictionary of settings, the path to an ini file (read when
            each experiment starts), or a function that returns either.
        """
        self.config[name] = value

    def gather_config(self):
        """The configuration as one flat dictionary of text values."""
        flat = {}
        for name, value in self.config.items():
            try:
                if callable(value):
                    value = value()
                if isinstance(value, str):
                    value = read_ini(value)
                flatten(value, name, flat)
            except Exception as err:
                flat[name] = f"could not be read: {err!r}"
        return flat

    def git_state(self):
        """The commit of the code, and whether files differ from it."""
        state = {}
        try:
            kwargs = dict(cwd=self.base_dir, capture_output=True, text=True, timeout=5)
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], **kwargs)
            if commit.returncode == 0:
                state['commit'] = commit.stdout.strip()
                dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], **kwargs)
                state['dirty'] = bool(dirty.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
        return state

    def replay_from(self, fn):
        """Use the seeds and the test order stored in a data file.

        The session seed is set right away, so call this before the
        experiments are loaded. The next run of the same experiment then
        gets the stored run seed and test order.
        """
        import h5py
        with h5py.File(fn, 'r') as file:
            grp = file['provenance']
            self.replay = {'experiment': str(grp.attrs['experiment']),
                           'run_seed': int(grp.attrs['run_seed']),
                           'script_sha256': str(grp.attrs['script_sha256']),
                           'order': np.array(grp['test_order']).astype(int).tolist(),
                           'file': os.path.abspath(fn)}
            self.session_seed = int(grp.attrs['session_seed'])
        print(f"provenance  - replaying {fn}: session seed {self.session_seed}, "
              f"run seed {self.replay['run_seed']}")

    # ---------------------------------------------------------- seeds
    def seed_load(self, name):
        """Seed the generators before an experiment script is loaded."""
        seed = derive_seed(self.session_seed, 'load', name)
        self.load_seeds[name] = seed
        seed_everything(seed)
        return seed

    # ---------------------------------------------------------- runs
    def relative_name(self, fn):
        """The name of a source file in the manifest."""
        try:
            rel = os.path.relpath(fn, self.base_dir)
        except ValueError:
            rel = None
        if rel is None or rel.startswith('..'):
            return 'external/' + os.path.basename(fn)
        return rel.replace(os.sep, '/')

    def snapshot(self, script):
        """Hash and keep the sources of a run. Returns the manifest."""
        files = [os.path.join(self.package_dir, fn)
                 for fn in sorted(os.listdir(self.package_dir)) if fn.endswith('.py')]
        files += self.extra_sources
        if script:
            files.append(script)
        sources, seen = [], set()
        for fn in files:
            if fn in seen or not os.path.isfile(fn):
                continue
            seen.add(fn)
            with open(fn, 'rb') as file:
                data = file.read()
            name = self.relative_name(fn)
            sources.append({'name': name, 'sha256': self.store.put(data, name),
                            'bytes': len(data)})
        sources.sort(key=lambda item: item['name'])
        return sources

    def environment(self):
        env = {'python': platform.python_version(), 'platform': platform.platform(),
               'argv': list(sys.argv), 'packages': {}}
        from importlib import metadata
        for name in ('numpy', 'pyglet', 'scipy', 'h5py', 'cupy'):
            try:
                env['packages'][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        try:
            from pyglet.gl import gl_info
            env['gl_renderer'] = gl_info.get_renderer()
            env['gl_version'] = gl_info.get_version_string()
        except Exception:
            pass
        return env

    def begin_run(self, exp):
        """Seed and take stock at the start of an experiment."""
        name = exp.name
        number = self.run_counts.get(name, 0)
        self.run_counts[name] = number + 1
        run_seed = derive_seed(self.session_seed, 'run', name, number)
        replayed = None
        if self.replay is not None and self.replay['experiment'] == name:
            run_seed = self.replay['run_seed']
            replayed = self.replay['file']
        script = getattr(exp, 'source_file', None)
        script_name = self.relative_name(script) if script else ''
        script_text, script_sha = '', ''
        if script and os.path.isfile(script):
            with open(script, 'rb') as file:
                data = file.read()
            script_sha = sha256_bytes(data)
            script_text = data.decode('utf-8', errors='replace')
        if replayed and script_sha != self.replay['script_sha256']:
            print(f"provenance  - WARNING: {script_name} is not the version that made {replayed}. "
                  "Restore that version to get the same stimulus.")
        sources = self.snapshot(script)
        config = self.gather_config()
        # the two lists go into the store too, under their own hashes, so
        # that the hashes in a seal are enough to find them again
        self.store.put(canonical(sources), 'sources.json')
        self.store.put(canonical(config), 'config.json')
        load_name = os.path.splitext(os.path.basename(script))[0] if script else ''
        self.run = {'experiment': name, 'run_number': number,
                    'session_seed': self.session_seed,
                    'load_seed': self.load_seeds.get(load_name, -1),
                    'run_seed': run_seed, 'started': clock(),
                    'script': script_name, 'script_sha256': script_sha,
                    'script_text': script_text, 'sources': sources,
                    'sources_sha256': sha256_bytes(canonical(sources)),
                    'config': config, 'config_sha256': sha256_bytes(canonical(config)),
                    'environment': self.environment(), 'order': [],
                    'replay_of': replayed or '', 'outputs': []}
        seed_everything(run_seed)

    def set_order(self, order):
        """Note the order of the tests, or replace it when replaying."""
        if self.run is None:
            return order
        if self.run['replay_of'] and len(self.replay['order']) == len(order):
            order = np.array(self.replay['order'])
        self.run['order'] = [int(num) for num in order]
        return order

    def add_output(self, fn, role='data'):
        """Note a file that this run writes, to seal it at the end."""
        if self.run is None or fn is None:
            return
        fn = os.path.abspath(fn)
        if all(item['path'] != fn for item in self.run['outputs']):
            self.run['outputs'].append({'path': fn, 'role': role})

    def write_h5(self, h5_file):
        """Store the record of this run in an open h5 file."""
        if self.run is None:
            return
        import h5py
        run = self.run
        grp = h5_file.require_group('provenance')
        for key in ('experiment', 'run_number', 'session_seed', 'load_seed', 'run_seed',
                    'started', 'script', 'script_sha256', 'sources_sha256', 'config_sha256',
                    'replay_of'):
            grp.attrs[key] = run[key]
        grp.attrs['format'] = FORMAT
        grp.attrs['user'] = getpass.getuser()
        grp.attrs['host'] = platform.node()
        grp.attrs['git_commit'] = self.git.get('commit', '')
        grp.attrs['git_dirty'] = bool(self.git.get('dirty', False))
        text = h5py.string_dtype()
        for key, val in (('script_source', run['script_text']),
                         ('sources', json.dumps(run['sources'])),
                         ('config', json.dumps(run['config'], sort_keys=True)),
                         ('environment', json.dumps(run['environment']))):
            if key in grp:
                del grp[key]
            grp.create_dataset(key, data=val, dtype=text)
        if 'test_order' in grp:
            del grp['test_order']
        grp.create_dataset('test_order', data=np.array(run['order'], dtype=int))

    def end_run(self, aborted=False):
        """Seal the files of the run that just ended, in the background."""
        if self.run is None:
            return
        run, self.run = self.run, None
        run['aborted'] = bool(aborted)
        run['stopped'] = clock()
        thread = threading.Thread(target=self.seal_safely, args=(run,), daemon=True)
        self.threads.append(thread)
        thread.start()

    def wait(self, timeout=120):
        """Wait for the seals that are still being written, and give
        the online ledger a moment to send them."""
        for thread in self.threads:
            thread.join(timeout)
        self.threads = []
        if self.online is not None:
            self.online.stop()

    def start_online(self, settings_fn, busy=None):
        """Send a copy of every ledger line to the place that the
        section [ledger] of the settings file names, if it names one
        (see holocore.ledger_online).

        Parameters
        ----------
        settings_fn : str
            The settings file.
        busy : function, default=None
            Returns True while nothing should be sent, like during a test.
        """
        from holocore import ledger_online
        self.online = ledger_online.start(self.prov_dir, settings_fn, busy=busy)

    # ---------------------------------------------------------- seals
    def seal_safely(self, run):
        try:
            self.seal(run)
        except Exception as err:
            print(f"provenance  - PROBLEM: could not seal {run['experiment']}: {err!r}")

    def stored_name(self, fn):
        """A file as named in a seal: relative to the data folder."""
        try:
            rel = os.path.relpath(fn, self.root)
        except ValueError:
            rel = None
        if rel is None or rel.startswith('..'):
            return os.path.basename(fn)
        return rel.replace(os.sep, '/')

    def seal(self, run):
        files = []
        for item in run['outputs']:
            fn = item['path']
            if os.path.isfile(fn):
                files.append({'role': item['role'], 'name': self.stored_name(fn),
                              'sha256': sha256_file(fn), 'bytes': os.path.getsize(fn)})
            else:
                files.append({'role': item['role'], 'name': self.stored_name(fn),
                              'sha256': '', 'bytes': -1})
        seal = {'format': FORMAT,
                'sealed_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                'experiment': run['experiment'], 'run_number': run['run_number'],
                'aborted': run['aborted'],
                'started': run['started'], 'stopped': run['stopped'],
                'user': getpass.getuser(), 'host': platform.node(),
                'session_seed': run['session_seed'], 'load_seed': run['load_seed'],
                'run_seed': run['run_seed'], 'test_order': run['order'],
                'script': run['script'], 'script_sha256': run['script_sha256'],
                'sources_sha256': run['sources_sha256'],
                'config_sha256': run['config_sha256'],
                'git_commit': self.git.get('commit', ''),
                'git_dirty': bool(self.git.get('dirty', False)),
                'files': files}
        # where the seal goes: next to the data file, or with the ledger
        made = [item['path'] for item in run['outputs'] if os.path.isfile(item['path'])]
        data = [item['path'] for item in run['outputs']
                if item['role'] == 'data' and os.path.isfile(item['path'])]
        stamp = time.strftime('%Y_%m_%d_%H_%M_%S')
        if data:
            seal_fn = os.path.splitext(data[0])[0] + '.seal.json'
        elif made:
            seal_fn = os.path.splitext(made[0])[0] + '.seal.json'
        else:
            seal_dir = os.path.join(self.prov_dir, 'seals')
            os.makedirs(seal_dir, exist_ok=True)
            seal_fn = os.path.join(seal_dir, f"{stamp}_no_files.seal.json")
        with self.lock:
            # the link to the seal before this one
            last = last_line(self.ledger_fn)
            seal['prev'] = json.loads(last)['seal_sha256'] if last else ZERO
            seal['seal_sha256'] = seal_hash(seal)
            line = json.dumps(seal, sort_keys=True) + '\n'
            with open(self.ledger_fn, 'a', encoding='utf-8') as file:
                file.write(line)
            with open(seal_fn, 'w', encoding='utf-8') as file:
                json.dump(seal, file, indent=1, sort_keys=True)
            self.last_seal = seal_fn
            print(f"provenance  - sealed {len(made)} file(s) of {run['experiment']}"
                  f"{' (aborted)' if run['aborted'] else ''}: {seal_fn}")
            self.index(self.database, seal)
            if self.archive:
                self.copy_to_archive(made + [seal_fn], line, run)
            if self.online is not None:
                try:
                    self.online.queue(line)
                except Exception as err:
                    print(f"provenance  - PROBLEM: could not put the line into the outbox of the online ledger: {err!r}")

    def index(self, database, seal):
        """Add a seal to a database. The ledger does not depend on it."""
        try:
            with open_db(database) as conn:
                index_seal(conn, seal, self.store, self.ledger_fn)
        except Exception as err:
            print(f"provenance  - PROBLEM: could not add the run to {database}: {err!r}. "
                  "It is in the ledger, and db-import can add it later.")

    def copy_to_archive(self, files, line, run):
        """Copy sealed files, the sources they point to and the ledger
        line. Nothing is overwritten."""
        try:
            os.makedirs(self.archive, exist_ok=True)
            # the versions of the scripts that this run points to
            store = ObjectStore(os.path.join(self.archive, 'objects'))
            for sha in ([item['sha256'] for item in run['sources']]
                        + [run['sources_sha256'], run['config_sha256']]):
                if not os.path.exists(store.path(sha)):
                    store.put(self.store.get(sha))
            for fn in files:
                dest = os.path.join(self.archive, self.stored_name(fn))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                if os.path.exists(dest):
                    print(f"provenance  - PROBLEM: {dest} is already in the archive, not copied")
                    continue
                shutil.copy2(fn, dest)
            ledger = os.path.join(self.archive, f"ledger-{platform.node()}.jsonl")
            with open(ledger, 'a', encoding='utf-8') as file:
                file.write(line)
        except (OSError, ValueError) as err:
            print(f"provenance  - PROBLEM: could not copy to the archive {self.archive}: {err}")
            return
        try:
            with open_db(os.path.join(self.archive, 'runs.sqlite')) as conn:
                index_seal(conn, json.loads(line), store, ledger)
        except Exception as err:
            print(f"provenance  - PROBLEM: could not add the run to the database in the archive: {err!r}")


recorder = Recorder()


# ------------------------------------------------------------ configuration
def read_ini(fn):
    """An ini file as a dictionary of sections."""
    parser = configparser.ConfigParser()
    parser.read(fn)
    return {section: dict(parser[section]) for section in parser.sections()}


def flatten(value, name, flat):
    """Add a nested dictionary to a flat one, with keys like a.b.c."""
    if isinstance(value, dict):
        for key, val in value.items():
            flatten(val, f"{name}.{key}", flat)
    else:
        flat[name] = '' if value is None else str(value)


# ------------------------------------------------------------ database
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    seal_sha256 TEXT PRIMARY KEY,   -- the name of the run: the hash of its seal
    prev TEXT,                      -- the seal before it in its ledger
    ledger TEXT,                    -- the ledger it came from
    sealed_at TEXT,                 -- local time, like 2026-12-24T13:40:39-0800
    started REAL, stopped REAL,     -- seconds since the epoch
    user TEXT, host TEXT,
    experiment TEXT, run_number INTEGER, aborted INTEGER,
    session_seed INTEGER, load_seed INTEGER, run_seed INTEGER,
    test_order TEXT,                -- json list
    script TEXT,                    -- the path of the experiment script
    script_sha256 TEXT,             -- its version: the name of its copy in the store
    sources_sha256 TEXT,            -- the list of all code and config files (table sources)
    config_sha256 TEXT,             -- the configuration (table config)
    git_commit TEXT, git_dirty INTEGER,
    seal TEXT                       -- the whole seal, as json
);
CREATE TABLE IF NOT EXISTS files (  -- the data file and the video of each run
    seal_sha256 TEXT, role TEXT, name TEXT, sha256 TEXT, bytes INTEGER,
    PRIMARY KEY (seal_sha256, name)
);
CREATE TABLE IF NOT EXISTS sources ( -- every file of code and config of a list
    sources_sha256 TEXT, name TEXT, sha256 TEXT, bytes INTEGER,
    PRIMARY KEY (sources_sha256, name)
);
CREATE TABLE IF NOT EXISTS config (  -- every setting of a configuration
    config_sha256 TEXT, key TEXT, value TEXT,
    PRIMARY KEY (config_sha256, key)
);
CREATE INDEX IF NOT EXISTS runs_started ON runs (started);
CREATE INDEX IF NOT EXISTS runs_user ON runs (user);
CREATE INDEX IF NOT EXISTS runs_script ON runs (script_sha256);
CREATE INDEX IF NOT EXISTS config_key ON config (key, value);
"""


class open_db():
    """Open (and if needed make) a database of runs, for a with block."""

    def __init__(self, fn):
        self.fn = fn

    def __enter__(self):
        folder = os.path.dirname(os.path.abspath(self.fn))
        os.makedirs(folder, exist_ok=True)
        self.conn = sqlite3.connect(self.fn, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        return self.conn

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.conn.commit()
        self.conn.close()


def index_seal(conn, seal, store=None, ledger=''):
    """Add one seal to the database. Adding it again changes nothing.

    The lists of sources and of settings that the seal points to are
    read from the store, if they are there.
    """
    key = seal['seal_sha256']
    conn.execute(
        "INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (key, seal.get('prev'), str(ledger), seal.get('sealed_at'), seal.get('started'),
         seal.get('stopped'), seal.get('user'), seal.get('host'), seal.get('experiment'),
         seal.get('run_number'), int(bool(seal.get('aborted'))), seal.get('session_seed'),
         seal.get('load_seed'), seal.get('run_seed'), json.dumps(seal.get('test_order', [])),
         seal.get('script'), seal.get('script_sha256'), seal.get('sources_sha256'),
         seal.get('config_sha256'), seal.get('git_commit'), int(bool(seal.get('git_dirty'))),
         json.dumps(seal, sort_keys=True)))
    for item in seal.get('files', []):
        conn.execute("INSERT OR IGNORE INTO files VALUES (?,?,?,?,?)",
                     (key, item['role'], item['name'], item['sha256'], item['bytes']))
    if store is None:
        return
    sha = seal.get('sources_sha256')
    if sha and not conn.execute("SELECT 1 FROM sources WHERE sources_sha256=? LIMIT 1", (sha,)).fetchone():
        try:
            for item in json.loads(store.get(sha)):
                conn.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?,?)",
                             (sha, item['name'], item['sha256'], item['bytes']))
        except (OSError, ValueError):
            pass
    sha = seal.get('config_sha256')
    if sha and not conn.execute("SELECT 1 FROM config WHERE config_sha256=? LIMIT 1", (sha,)).fetchone():
        try:
            for name, value in json.loads(store.get(sha)).items():
                conn.execute("INSERT OR IGNORE INTO config VALUES (?,?,?)", (sha, name, value))
        except (OSError, ValueError):
            pass


def import_ledger(database, ledger_fn, objects=None):
    """Add the seals of a ledger to a database.

    Parameters
    ----------
    database : str
        The sqlite file, made if it is not there.
    ledger_fn : str
        The ledger. Its chain is checked first, and nothing is added
        from a ledger with a broken chain.
    objects : str, default=None
        The store of sources, by default the folder objects next to
        the ledger.

    Returns
    -------
    added, total : int
        How many runs were new, and how many the ledger has.
    """
    seals, problems = check_ledger(ledger_fn)
    if problems:
        raise ValueError(f"the chain of {ledger_fn} is broken: " + '; '.join(problems[:3]))
    if objects is None:
        objects = os.path.join(os.path.dirname(os.path.abspath(ledger_fn)), 'objects')
    store = ObjectStore(objects) if os.path.isdir(objects) else None
    with open_db(database) as conn:
        before = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        for seal in seals:
            index_seal(conn, seal, store, os.path.abspath(ledger_fn))
        after = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    return after - before, len(seals)


def to_epoch(text):
    """Seconds since the epoch of a date like 2026-12-24 or 2026-12-24T13:30."""
    for form in ('%Y-%m-%dT%H:%M:%S', '%Y-%m-%dT%H:%M', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%d'):
        try:
            return time.mktime(time.strptime(text, form))
        except ValueError:
            continue
    raise ValueError(f"cannot read the date {text}. Write it like 2026-12-24 or 2026-12-24T13:30")


def query(database, user=None, host=None, experiment=None, since=None, until=None,
          script=None, config=None, aborted=None, file=None):
    """Find runs in the database.

    Parameters
    ----------
    database : str
        The sqlite file.
    user, host, experiment : str, default=None
        Only runs of this user, on this computer, of this experiment.
    since, until : str or float, default=None
        Only runs that started in this period: dates like 2026-12-24 or
        2026-12-24T13:30, or seconds since the epoch.
    script : str, default=None
        Only runs of this version of a script: the start of its hash, or
        a part of its path for all versions of it.
    config : dict, default=None
        Only runs with these settings, like
        {'tracking.experiment_parameters.genotype': 'CS'}.
    aborted : bool, default=None
        Only runs that were (or were not) aborted.
    file : str, default=None
        Only the run that made the file with this name or hash.

    Returns
    -------
    runs : list of dict
        One per run, oldest first, with the columns of the table runs
        and with 'files', the list of the files it made.
    """
    where, params = [], []
    for column, value in (('user', user), ('host', host), ('experiment', experiment)):
        if value is not None:
            where.append(f"{column} = ?")
            params.append(value)
    if since is not None:
        where.append("started >= ?")
        params.append(to_epoch(since) if isinstance(since, str) else float(since))
    if until is not None:
        where.append("started < ?")
        params.append(to_epoch(until) if isinstance(until, str) else float(until))
    if script is not None:
        where.append("(script_sha256 LIKE ? OR script LIKE ?)")
        params += [script.lower() + '%', '%' + script + '%']
    if aborted is not None:
        where.append("aborted = ?")
        params.append(int(bool(aborted)))
    for key, value in (config or {}).items():
        where.append("config_sha256 IN (SELECT config_sha256 FROM config WHERE key = ? AND value = ?)")
        params += [key, str(value)]
    if file is not None:
        where.append("seal_sha256 IN (SELECT seal_sha256 FROM files WHERE name LIKE ? OR sha256 LIKE ?)")
        params += ['%' + file, file.lower() + '%']
    sql = "SELECT * FROM runs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY started"
    with open_db(database) as conn:
        runs = [dict(row) for row in conn.execute(sql, params)]
        for run in runs:
            run['files'] = [dict(row) for row in conn.execute(
                "SELECT role, name, sha256, bytes FROM files WHERE seal_sha256 = ?", (run['seal_sha256'],))]
    return runs


# ------------------------------------------------------------ checking
def find_root(fn):
    """The data folder above a file: the one with a folder provenance."""
    folder = os.path.dirname(os.path.abspath(fn))
    while True:
        if os.path.isdir(os.path.join(folder, 'provenance')):
            return folder
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent


def find_seal(fn):
    """The seal file of a data file or a video (or the seal itself)."""
    fn = os.path.abspath(fn)
    if fn.endswith('.seal.json'):
        return fn
    folder, base = os.path.split(fn)
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.seal.json'):
            continue
        try:
            with open(os.path.join(folder, name), 'r', encoding='utf-8') as file:
                seal = json.load(file)
        except (OSError, ValueError):
            continue
        if any(os.path.basename(item['name']) == base for item in seal.get('files', [])):
            return os.path.join(folder, name)
    return None


def check_ledger(ledger_fn):
    """Walk the chain of a ledger.

    Returns
    -------
    seals : list of dict
        The seals, in order.
    problems : list of str
        What is wrong with the chain, empty if nothing.
    """
    seals, problems = [], []
    prev = ZERO
    with open(ledger_fn, 'r', encoding='utf-8') as file:
        for num, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                seal = json.loads(line)
            except ValueError:
                problems.append(f"line {num} cannot be read")
                continue
            if seal_hash(seal) != seal.get('seal_sha256'):
                problems.append(f"line {num} was changed after it was sealed")
            if seal.get('prev') != prev:
                problems.append(f"line {num} does not follow the line before it "
                                "(a line was removed, added or moved)")
            prev = seal.get('seal_sha256')
            seals.append(seal)
    return seals, problems


def count_video_frames(fn):
    """The number of frames in a video, or None without ffprobe."""
    ffprobe = shutil.which('ffprobe')
    if ffprobe is None:
        return None
    cmd = [ffprobe, '-v', 'error', '-select_streams', 'v:0', '-count_packets',
           '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', fn]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout
        return int(out.strip().strip(','))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def verify(fn, root=None, ledgers=None):
    """Check a sealed file against its seal and the ledger.

    Parameters
    ----------
    fn : str
        A data file, a video or a seal file.
    root : str, default=None
        The data folder, by default the folder above fn that has a
        folder provenance.
    ledgers : list of str, default=None
        Ledgers to look the seal up in, by default the one in root. Give
        the copy in the archive to check against that.

    Returns
    -------
    checks : list of (str, bool or None, str)
        What was checked, whether it held (None if it could not be
        checked) and a detail.
    """
    checks = []
    seal_fn = find_seal(fn)
    if seal_fn is None:
        return [('a seal for this file', False, 'no .seal.json next to it names this file')]
    with open(seal_fn, 'r', encoding='utf-8') as file:
        seal = json.load(file)
    checks.append(('the seal itself is unchanged', seal_hash(seal) == seal.get('seal_sha256'),
                   os.path.basename(seal_fn)))
    if root is None:
        root = find_root(seal_fn)
    seal_dir = os.path.dirname(seal_fn)
    paths = {}
    for item in seal['files']:
        candidates = [os.path.join(seal_dir, os.path.basename(item['name']))]
        if root:
            candidates.insert(0, os.path.join(root, item['name']))
        path = next((cand for cand in candidates if os.path.isfile(cand)), None)
        label = f"{item['role']} file {os.path.basename(item['name'])}"
        if item['bytes'] < 0:
            checks.append((label, None, 'did not exist when the run was sealed'))
        elif path is None:
            checks.append((label, False, 'missing'))
        else:
            same = sha256_file(path) == item['sha256']
            checks.append((label, same, 'matches the seal' if same else 'CHANGED since it was sealed'))
            paths[item['role']] = path
    # the ledger
    if ledgers is None:
        ledgers = [os.path.join(root, 'provenance', 'ledger.jsonl')] if root else []
    for ledger_fn in ledgers:
        label = f"ledger {ledger_fn}"
        if not os.path.isfile(ledger_fn):
            checks.append((label, False, 'missing'))
            continue
        seals, problems = check_ledger(ledger_fn)
        checks.append((label + ': chain', not problems,
                       f"{len(seals)} seals" if not problems else '; '.join(problems[:3])))
        found = any(item.get('seal_sha256') == seal.get('seal_sha256') for item in seals)
        checks.append((label + ': has this seal', found, ''))
    # what the data file says about itself
    if 'data' in paths:
        try:
            import h5py
        except ImportError:
            h5py = None
        if h5py is not None:
            with h5py.File(paths['data'], 'r') as file:
                if 'provenance' in file:
                    grp = file['provenance']
                    text = grp['script_source'][()]
                    if not isinstance(text, bytes):
                        text = str(text).encode('utf-8')
                    checks.append(('the script text in the data file matches its hash',
                                   sha256_bytes(text) == str(grp.attrs['script_sha256']), ''))
                    sources = json.loads(as_text(grp['sources'][()]))
                    checks.append(('seeds in the data file match the seal',
                                   int(grp.attrs['run_seed']) == seal['run_seed']
                                   and int(grp.attrs['session_seed']) == seal['session_seed'], ''))
                    checks.append(('script and sources in the data file match the seal',
                                   str(grp.attrs['script_sha256']) == seal['script_sha256']
                                   and sha256_bytes(canonical(sources)) == seal['sources_sha256'], ''))
                    if root:
                        store = ObjectStore(os.path.join(root, 'provenance', 'objects'))
                        missing = []
                        for item in sources:
                            try:
                                store.get(item['sha256'])
                            except (OSError, ValueError):
                                missing.append(item['name'])
                        checks.append(('every source file is in the store', not missing,
                                       f"{len(sources)} files" if not missing else 'missing or changed: ' + ', '.join(missing)))
                if 'video_frames' in file and 'video' in paths:
                    logged = len(file['video_frames']['time'])
                    counted = count_video_frames(paths['video'])
                    if counted is None:
                        checks.append(('one sync entry per video frame', None, 'ffprobe not found'))
                    else:
                        checks.append(('one sync entry per video frame', logged == counted,
                                       f"{logged} entries, {counted} frames"))
    return checks


def as_text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def restore(fn, out_dir, root=None):
    """Write the sources of a run, as they were, into a new folder."""
    import h5py
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise FileExistsError(f"{out_dir} is not empty")
    if root is None:
        root = find_root(fn)
    if root is None:
        raise FileNotFoundError("cannot find the data folder with the folder provenance")
    store = ObjectStore(os.path.join(root, 'provenance', 'objects'))
    with h5py.File(fn, 'r') as file:
        sources = json.loads(as_text(file['provenance']['sources'][()]))
    for item in sources:
        dest = os.path.join(out_dir, *item['name'].split('/'))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'wb') as file:
            file.write(store.get(item['sha256']))
    return [item['name'] for item in sources]


def show(fn):
    """Print the record of a run from its data file."""
    import h5py
    with h5py.File(fn, 'r') as file:
        grp = file['provenance']
        for key in sorted(grp.attrs.keys()):
            print(f"{key:15s} {grp.attrs[key]}")
        print(f"{'test_order':15s} {np.array(grp['test_order']).tolist()}")
        for item in json.loads(as_text(grp['sources'][()])):
            print(f"  {item['sha256'][:12]}  {item['bytes']:8d}  {item['name']}")
        env = json.loads(as_text(grp['environment'][()]))
        print(f"{'environment':15s} python {env.get('python')}, {env.get('packages')}, {env.get('gl_renderer', '')}")


def settings_data_dir(settings_fn='holocube_settings.ini'):
    """The data folder that the settings file of the rig names (data
    under [run]), or the folder data if there is no such file or line."""
    import configparser
    info = configparser.ConfigParser(inline_comment_prefixes=(';',))
    try:
        info.read(settings_fn, encoding='utf-8')
        folder = info.get('run', 'data', fallback='').strip()
    except configparser.Error:
        folder = ''
    return folder if folder and folder.lower() != 'none' else 'data'


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        prog='python -m holocore.provenance',
        description="Check sealed data, or rebuild the code that made it.")
    data_dir = settings_data_dir()
    sub = parser.add_subparsers(dest='command', required=True)
    cmd = sub.add_parser('verify', help="check a data file, a video or a seal")
    cmd.add_argument('file')
    cmd.add_argument('--root', help="the data folder (default: found from the file)")
    cmd.add_argument('--ledger', action='append',
                     help="a ledger to check against, like the copy in the archive")
    cmd = sub.add_parser('ledger', help="check the chain of a ledger")
    cmd.add_argument('ledger', nargs='?', default=os.path.join(data_dir, 'provenance', 'ledger.jsonl'))
    cmd = sub.add_parser('restore', help="write the sources of a run into a new folder")
    cmd.add_argument('file')
    cmd.add_argument('out_dir')
    cmd.add_argument('--root')
    cmd = sub.add_parser('show', help="print the record of a run")
    cmd.add_argument('file')
    default_db = os.path.join(data_dir, 'provenance', 'runs.sqlite')
    cmd = sub.add_parser('query', help="find runs in the database")
    cmd.add_argument('--database', default=default_db)
    cmd.add_argument('--user')
    cmd.add_argument('--host')
    cmd.add_argument('--experiment')
    cmd.add_argument('--since', help="like 2026-12-24 or 2026-12-24T13:30")
    cmd.add_argument('--until')
    cmd.add_argument('--script', help="the start of the hash of a script version, or a part of its path")
    cmd.add_argument('--config', action='append', default=[], metavar='KEY=VALUE',
                     help="a setting, like tracking.experiment_parameters.genotype=CS (can be given more than once)")
    cmd.add_argument('--file', help="the name or the hash of a data file or a video")
    cmd.add_argument('--aborted', action='store_true', help="only aborted runs")
    cmd.add_argument('--last', type=int, default=None, metavar='N', help="only the N newest of them")
    cmd.add_argument('--settings', action='store_true', help="also print the configuration of each run")
    cmd.add_argument('--sql', help="run this SELECT instead, on the tables runs, files, sources and config")
    cmd = sub.add_parser('db-import', help="add the runs of ledgers to a database (or make it again)")
    cmd.add_argument('ledgers', nargs='+')
    cmd.add_argument('--database', default=default_db)
    cmd.add_argument('--objects', help="the store of sources (default: the folder objects next to each ledger)")
    cmd = sub.add_parser('cat', help="print a stored version of a script, by the start of its hash")
    cmd.add_argument('sha256')
    cmd.add_argument('--objects', default=os.path.join(data_dir, 'provenance', 'objects'))
    args = parser.parse_args(argv)
    if args.command in ('verify', 'restore', 'show') and not os.path.isfile(args.file):
        print(f"there is no file {args.file}")
        return 2
    if args.command == 'verify':
        checks = verify(args.file, root=args.root, ledgers=args.ledger)
        for name, ok, detail in checks:
            mark = {True: 'ok  ', False: 'FAIL', None: '?   '}[ok]
            print(f"[{mark}] {name}{': ' + detail if detail else ''}")
        failed = [name for name, ok, detail in checks if ok is False]
        print('\nNOT VERIFIED' if failed else '\nverified')
        return 1 if failed else 0
    if args.command == 'ledger':
        seals, problems = check_ledger(args.ledger)
        for seal in seals:
            names = ', '.join(os.path.basename(item['name']) for item in seal['files'])
            print(f"{seal['sealed_at']}  {seal['user']:12s} {seal['experiment']:20s} "
                  f"{'aborted ' if seal['aborted'] else ''}{names}")
        for problem in problems:
            print('PROBLEM: ' + problem)
        print(f"\n{len(seals)} seals, " + ('CHAIN BROKEN' if problems else 'chain intact'))
        return 1 if problems else 0
    if args.command == 'restore':
        names = restore(args.file, args.out_dir, root=args.root)
        print(f"wrote {len(names)} files into {args.out_dir}")
        return 0
    if args.command == 'show':
        show(args.file)
        return 0
    if args.command == 'query':
        if not os.path.isfile(args.database):
            print(f"there is no database {args.database}")
            return 1
        if args.sql:
            if not args.sql.lstrip().lower().startswith('select'):
                print("only SELECT statements are run here")
                return 1
            # open it so that it cannot be written to
            conn = sqlite3.connect('file:' + os.path.abspath(args.database).replace(os.sep, '/') + '?mode=ro', uri=True)
            cursor = conn.execute(args.sql)
            print('\t'.join(col[0] for col in cursor.description))
            for row in cursor:
                print('\t'.join(str(val) for val in row))
            conn.close()
            return 0
        settings = dict(item.split('=', 1) for item in args.config)
        runs = query(args.database, user=args.user, host=args.host, experiment=args.experiment,
                     since=args.since, until=args.until, script=args.script, config=settings,
                     aborted=True if args.aborted else None, file=args.file)
        found = len(runs)
        if args.last is not None:
            runs = sorted(runs, key=lambda run: run['sealed_at'])[-max(args.last, 0):] if args.last > 0 else []
        for run in runs:
            names = ', '.join(os.path.basename(item['name']) for item in run['files'])
            print(f"{run['sealed_at']}  {run['user']:12s} {run['host']:16s} {run['experiment']:20s} "
                  f"script {run['script_sha256'][:12]}  config {run['config_sha256'][:12]}  "
                  f"{'ABORTED ' if run['aborted'] else ''}{names}")
            if args.settings:
                with open_db(args.database) as conn:
                    for row in conn.execute("SELECT key, value FROM config WHERE config_sha256 = ? ORDER BY key",
                                            (run['config_sha256'],)):
                        print(f"      {row['key']} = {row['value']}")
        print(f"\n{len(runs)} runs" + (f" (the newest of {found})" if found != len(runs) else ''))
        return 0
    if args.command == 'db-import':
        for ledger_fn in args.ledgers:
            try:
                added, total = import_ledger(args.database, ledger_fn, objects=args.objects)
            except ValueError as err:
                print(f"NOT ADDED: {err}")
                return 1
            print(f"{ledger_fn}: {total} runs, {added} new in {args.database}")
        return 0
    if args.command == 'cat':
        store = ObjectStore(args.objects)
        sys.stdout.write(store.get(store.find(args.sha256)).decode('utf-8', errors='replace'))
        return 0


if __name__ == '__main__':
    sys.exit(main())
