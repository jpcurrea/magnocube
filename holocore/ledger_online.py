"""A copy of the ledger somewhere that the rig can add to but not change.

Every sealed run adds one line to the ledger (holocore.provenance): a
few hundred bytes with the hashes of its data file, its video and its
scripts, and the hash of the line before. The files themselves stay on
the lab's storage. If a copy of each line also sits somewhere that
nobody at the rig can change or delete, then no file can be changed
afterwards without it showing: the file no longer fits its line, and
the line cannot be made to fit.

This module sends each line there, once its run is sealed:

- The line first goes into an outbox, a folder next to the ledger. So
  nothing is lost when the rig is offline: what is in the outbox is
  sent later, oldest first, and tried again with longer and longer
  waits.
- Nothing is sent while a test is recorded.
- For every line that arrived, a receipt is kept in receipts.jsonl,
  with the time that the other side gave it.

Where it goes is set under [ledger] in the settings file (see
holocube_settings.example.ini):

    kind = s3       object storage that speaks the S3 protocol, with
                    Object Lock: Amazon S3, Backblaze B2 and others. The
                    key of the rig should be allowed to write and
                    nothing else.
    kind = http     any address that takes a POST of the line, like a
                    small web app that adds a row to a sheet.
    kind = folder   a folder, like a share. Only as good as the rights
                    on that folder; mostly for trying this out.
    kind = none     nothing is sent (the default).

PLACEHOLDER(user): which of these it is, and the bucket, the key and
how long entries stay locked, are yours to choose (planned for Monday
2026-12-28). Until [ledger] is filled in, nothing is sent anywhere.

The S3 and http parts were only run against stand-ins on this
computer, never against a real service.

From a terminal:

    python -m holocore.ledger_online status
    python -m holocore.ledger_online send
    python -m holocore.ledger_online check [ledger.jsonl]

status says what waits in the outbox, send tries to send it now, and
check compares a ledger with what is online, line by line (with S3 it
needs a key that may read, which is not the key of the rig).
"""
import argparse
import base64
import configparser
import datetime
import hashlib
import hmac
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SETTINGS_FN = 'holocube_settings.ini'
DEFAULTS = {'kind': 'none', 'folder': '', 'endpoint': '', 'region': 'us-east-1', 'bucket': '',
            'prefix': 'ledger', 'access_key_env': 'HOLOCUBE_LEDGER_KEY_ID',
            'secret_key_env': 'HOLOCUBE_LEDGER_KEY', 'key_file': '', 'lock_mode': 'COMPLIANCE',
            'lock_days': '3650', 'no_overwrite': 'yes', 'url': '', 'token_env': 'HOLOCUBE_LEDGER_TOKEN', 'timeout': '20'}


def read_settings(fn=SETTINGS_FN):
    """The [ledger] section of a settings file, with the defaults for
    what it leaves out. A file that is not there gives kind = none."""
    settings = dict(DEFAULTS)
    if fn and os.path.isfile(fn):
        info = configparser.ConfigParser(inline_comment_prefixes=(';',))
        info.read(fn, encoding='utf-8')
        if info.has_section('ledger'):
            for key, val in info['ledger'].items():
                settings[key] = val.strip()
    settings['kind'] = settings['kind'].lower() or 'none'
    return settings


def object_name(line):
    """The name that a ledger line gets on the other side: who sealed
    it, when its run started, and the start of its hash. It only
    depends on the line, so a line can be looked up again."""
    seal = json.loads(line)
    host = re.sub(r'[^A-Za-z0-9_.-]', '_', str(seal.get('host', 'rig'))) or 'rig'
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime(float(seal.get('started', 0) or 0)))
    return f"{host}/{stamp}_{seal['seal_sha256'][:16]}.json"


# ---------------------------------------------------------------- where it goes
class Refused(Exception):
    """The other side has this name already, with something else in it."""


class FolderStore():
    """A folder as the place of the copies. Nothing is overwritten."""
    kind = 'folder'

    def __init__(self, settings):
        if not settings['folder']:
            raise ValueError("[ledger] kind = folder needs folder = the folder")
        self.root = os.path.abspath(settings['folder'])

    def describe(self):
        return self.root

    def path(self, name):
        return os.path.join(self.root, *name.split('/'))

    def put(self, name, data):
        dest = self.path(name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            with open(dest, 'xb') as file:        # fails if it is there already
                file.write(data)
        except FileExistsError:
            if self.get(name) != data:
                raise Refused(f"{dest} is there already, with other content")
        return {'server_time': os.path.getmtime(dest)}

    def get(self, name):
        try:
            with open(self.path(name), 'rb') as file:
                return file.read()
        except FileNotFoundError:
            return None

    def names(self):
        out = []
        for base, _, files in os.walk(self.root):
            for fn in files:
                out.append(os.path.relpath(os.path.join(base, fn), self.root).replace(os.sep, '/'))
        return sorted(out)


def sign_v4(method, url, headers, payload_sha256, access_key, secret_key, region, service='s3'):
    """The Authorization header of AWS Signature Version 4.

    Parameters
    ----------
    method : str
        'PUT', 'GET' and so on.
    url : str
        The whole address, with its path and query already encoded.
    headers : dict
        The headers that are sent, x-amz-date among them. All are signed.
    payload_sha256 : str
        The sha256 of the body, as hex.

    Returns
    -------
    str
        The value for the header Authorization.
    """
    parts = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    canonical_query = '&'.join(f"{urllib.parse.quote(key, safe='-_.~')}={urllib.parse.quote(val, safe='-_.~')}"
                               for key, val in sorted(query))
    lower = {key.lower(): ' '.join(str(val).split()) for key, val in headers.items()}
    lower.setdefault('host', parts.netloc)
    signed = ';'.join(sorted(lower))
    canonical = '\n'.join([method, parts.path or '/', canonical_query,
                           ''.join(f"{key}:{lower[key]}\n" for key in sorted(lower)),
                           signed, payload_sha256])
    amz_date = lower['x-amz-date']
    scope = f"{amz_date[:8]}/{region}/{service}/aws4_request"
    to_sign = '\n'.join(['AWS4-HMAC-SHA256', amz_date, scope,
                         hashlib.sha256(canonical.encode('utf-8')).hexdigest()])
    key = ('AWS4' + secret_key).encode('utf-8')
    for part in (amz_date[:8], region, service, 'aws4_request'):
        key = hmac.new(key, part.encode('utf-8'), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode('utf-8'), hashlib.sha256).hexdigest()
    return (f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
            f"SignedHeaders={signed}, Signature={signature}")


def server_time(headers):
    """The time in the Date header of an answer, as seconds, or None."""
    try:
        from email.utils import parsedate_to_datetime
        return parsedate_to_datetime(headers.get('Date')).timestamp()
    except Exception:
        return None


class S3Store():
    """A bucket of object storage that speaks the S3 protocol.

    Each line is one object. With Object Lock on the bucket, an object
    cannot be overwritten or deleted until its lock runs out, by anyone.

    Not run against a real service yet (see the top of this file).
    """
    kind = 's3'

    def __init__(self, settings):
        for key in ('endpoint', 'bucket'):
            if not settings[key]:
                raise ValueError(f"[ledger] kind = s3 needs {key} =")
        self.endpoint = settings['endpoint'].rstrip('/')
        self.bucket, self.region = settings['bucket'], settings['region']
        self.prefix = settings['prefix'].strip('/')
        self.lock_mode = settings['lock_mode'].upper()
        self.lock_days = float(settings['lock_days'])
        self.no_overwrite = settings['no_overwrite'].lower() in ('yes', 'true', 'on', '1')
        self.timeout = float(settings['timeout'])
        self.access_key, self.secret_key = read_keys(settings)

    def describe(self):
        return f"{self.endpoint}/{self.bucket}/{self.prefix}"

    def address(self, name='', query=''):
        key = '/'.join(part for part in (self.prefix, name) if part)
        path = urllib.parse.quote(f"/{self.bucket}/{key}" if key else f"/{self.bucket}", safe='/-_.~')
        return self.endpoint + path + (f"?{query}" if query else '')

    def request(self, method, url, data=b'', more=None):
        now = datetime.datetime.now(datetime.timezone.utc)
        digest = hashlib.sha256(data).hexdigest()
        headers = {'x-amz-date': now.strftime('%Y%m%dT%H%M%SZ'), 'x-amz-content-sha256': digest}
        headers.update(more or {})
        headers['Authorization'] = sign_v4(method, url, headers, digest, self.access_key,
                                           self.secret_key, self.region)
        req = urllib.request.Request(url, data=data if method in ('PUT', 'POST') else None,
                                     headers=headers, method=method)
        return urllib.request.urlopen(req, timeout=self.timeout)

    def put(self, name, data):
        more = {'Content-Type': 'application/json',
                # asked for with Object Lock, so that a damaged upload is refused
                'Content-MD5': base64.b64encode(hashlib.md5(data).digest()).decode('ascii')}
        if self.no_overwrite:
            # do not replace an object that is there already.
            # PLACEHOLDER(user): Amazon S3 takes this header; check that the
            # service you choose does, and set no_overwrite = no if it does
            # not (with Object Lock a second upload cannot remove the first
            # anyway: it becomes a second version next to it)
            more['If-None-Match'] = '*'
        if self.lock_mode in ('COMPLIANCE', 'GOVERNANCE'):
            until = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=self.lock_days)
            more['x-amz-object-lock-mode'] = self.lock_mode
            more['x-amz-object-lock-retain-until-date'] = until.strftime('%Y-%m-%dT%H:%M:%SZ')
        try:
            with self.request('PUT', self.address(name), data, more) as answer:
                return {'server_time': server_time(answer.headers),
                        'etag': answer.headers.get('ETag', ''),
                        'version': answer.headers.get('x-amz-version-id', '')}
        except urllib.error.HTTPError as err:
            if err.code == 412:
                # It is there already: an earlier try arrived although its
                # answer did not (a timeout). The name holds the start of the
                # hash of the line, so it is this line unless someone put
                # another there on purpose, which the key of the rig cannot
                # tell (it cannot read). The receipt says so, and check,
                # with a key that can read, compares the content
                return {'server_time': server_time(err.headers), 'already_there': True}
            raise

    def get(self, name):
        try:
            with self.request('GET', self.address(name)) as answer:
                return answer.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            raise

    def names(self):
        out, token = [], None
        while True:
            query = {'list-type': '2', 'prefix': self.prefix + '/' if self.prefix else ''}
            if token:
                query['continuation-token'] = token
            url = self.address(query=urllib.parse.urlencode(sorted(query.items()), quote_via=urllib.parse.quote))
            with self.request('GET', url) as answer:
                text = answer.read().decode('utf-8')
            for key in re.findall(r'<Key>(.*?)</Key>', text):
                out.append(key[len(self.prefix) + 1:] if self.prefix else key)
            found = re.search(r'<NextContinuationToken>(.*?)</NextContinuationToken>', text)
            if not found:
                return sorted(out)
            token = found.group(1)


class HttpStore():
    """An address that takes each line as the body of a POST, with the
    name of the line in the header X-Ledger-Name and, if there is one,
    a token as Authorization: Bearer. An answer of 200 to 299 means
    that it was kept. Not run against a real service yet."""
    kind = 'http'

    def __init__(self, settings):
        if not settings['url']:
            raise ValueError("[ledger] kind = http needs url =")
        self.url = settings['url']
        self.token = os.environ.get(settings['token_env'], '') if settings['token_env'] else ''
        self.timeout = float(settings['timeout'])

    def describe(self):
        return self.url

    def put(self, name, data):
        headers = {'Content-Type': 'application/json', 'X-Ledger-Name': name}
        if self.token:
            headers['Authorization'] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url, data=data, headers=headers, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as answer:
                return {'server_time': server_time(answer.headers), 'answer': answer.read(200).decode('utf-8', 'replace')}
        except urllib.error.HTTPError as err:
            if err.code == 409:
                # as for S3: an earlier try arrived
                return {'server_time': server_time(err.headers), 'already_there': True}
            raise

    def get(self, name):
        raise NotImplementedError("an http address only takes lines: check them where they are kept")

    def names(self):
        raise NotImplementedError("an http address only takes lines: check them where they are kept")


def read_keys(settings):
    """The key for the storage: from the two environment variables
    named in the settings, or from the two lines of key_file. They are
    never written into the settings file, which is kept with every run."""
    access = os.environ.get(settings['access_key_env'], '') if settings['access_key_env'] else ''
    secret = os.environ.get(settings['secret_key_env'], '') if settings['secret_key_env'] else ''
    if not (access and secret) and settings['key_file']:
        with open(os.path.expanduser(settings['key_file']), 'r', encoding='utf-8') as file:
            lines = [line.strip() for line in file if line.strip()]
        access, secret = lines[0], lines[1]
    if not (access and secret):
        raise ValueError(f"no key for the ledger: set {settings['access_key_env']} and "
                         f"{settings['secret_key_env']}, or key_file under [ledger]")
    return access, secret


def make_store(settings):
    """The place that the settings name, or None for kind = none."""
    kind = settings['kind']
    if kind == 'none':
        return None
    if kind not in ('folder', 's3', 'http'):
        raise ValueError(f"[ledger] kind = {kind}: it is none, folder, s3 or http")
    return {'folder': FolderStore, 's3': S3Store, 'http': HttpStore}[kind](settings)


# ---------------------------------------------------------------- sending
class OnlineLedger():
    """Sends the lines of a ledger, from an outbox, in a thread.

    Parameters
    ----------
    prov_dir : str
        The folder provenance of the data folder, where the ledger is.
    store : FolderStore, S3Store or HttpStore
        Where the copies go.
    busy : function, default=None
        Returns True while nothing should be sent, like during a test.
    waits : tuple of float
        How long to wait after a failure: the first time, the second
        time and so on. The last one is used from then on.
    """
    def __init__(self, prov_dir, store, busy=None, waits=(5, 15, 60, 300, 900)):
        self.prov_dir, self.store = prov_dir, store
        self.outbox = os.path.join(prov_dir, 'outbox')
        self.receipts_fn = os.path.join(prov_dir, 'receipts.jsonl')
        os.makedirs(self.outbox, exist_ok=True)
        self.busy = busy or (lambda: False)
        self.waits = tuple(waits)
        self.failures = 0
        self.last_problem = ''
        self.wake = threading.Event()
        self.stopping = False
        self.lock = threading.Lock()
        self.thread = None

    def pending(self):
        """The lines that wait, oldest first, as (path, name)."""
        out = []
        for fn in sorted(os.listdir(self.outbox)):
            if fn.endswith('.json'):
                out.append(os.path.join(self.outbox, fn))
        return out

    def queue(self, line):
        """Put a ledger line into the outbox and wake the sender."""
        seal = json.loads(line)
        fn = os.path.join(self.outbox, f"{int(float(seal.get('started', 0) or 0) * 1000):015d}_{seal['seal_sha256'][:16]}.json")
        temp = fn + '.part'
        with open(temp, 'w', encoding='utf-8', newline='') as file:
            file.write(line)
        os.replace(temp, fn)
        self.wake.set()

    def start(self):
        if self.thread is None or not self.thread.is_alive():
            self.stopping = False
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        self.wake.set()

    def run(self):
        while not self.stopping:
            wait = None
            if self.busy():
                wait = 1.
            elif self.pending():
                sent, problem = self.send_all()
                if problem:
                    wait = self.waits[min(self.failures - 1, len(self.waits) - 1)]
                    print(f"ledger      - could not send ({problem}). {len(self.pending())} line(s) wait, "
                          f"next try in {wait:g} s")
            self.wake.clear()
            if self.stopping:
                break
            if self.pending() and wait is None:
                continue
            self.wake.wait(wait)

    def send_all(self):
        """Send what is in the outbox, oldest first, and stop at the
        first that does not go, so that the lines arrive in order.

        Returns
        -------
        sent : int
            How many went.
        problem : str
            What stopped it, or '' if the outbox is empty now.
        """
        sent = 0
        with self.lock:
            for fn in self.pending():
                if self.busy():
                    return sent, ''
                with open(fn, 'r', encoding='utf-8', newline='') as file:
                    line = file.read()
                name = object_name(line)
                note = ''
                try:
                    answer = self.store.put(name, line.encode('utf-8'))
                except Refused as err:
                    # nothing more can be done from here: keep the line
                    # aside, say so loudly, and go on with the next
                    note = str(err)
                    answer = {'server_time': None}
                    print(f"ledger      - PROBLEM: {err}. The line is kept in {self.outbox}/refused")
                except Exception as err:
                    self.failures += 1
                    self.last_problem = f"{type(err).__name__}: {err}"
                    return sent, self.last_problem
                self.failures, self.last_problem = 0, ''
                receipt = {'seal_sha256': json.loads(line)['seal_sha256'], 'name': name,
                           'to': f"{self.store.kind}: {self.store.describe()}",
                           'sent_at': time.time(), 'refused': note}
                receipt.update(answer)
                with open(self.receipts_fn, 'a', encoding='utf-8') as file:
                    file.write(json.dumps(receipt, sort_keys=True) + '\n')
                if note:
                    os.makedirs(os.path.join(self.outbox, 'refused'), exist_ok=True)
                    shutil.move(fn, os.path.join(self.outbox, 'refused', os.path.basename(fn)))
                else:
                    os.remove(fn)
                    sent += 1
        return sent, ''

    def stop(self, timeout=10.):
        """Give what waits one more chance, then stop the thread. What
        is still in the outbox is sent the next time."""
        if self.thread is not None and self.thread.is_alive():
            end = time.time() + timeout
            self.wake.set()
            while self.pending() and not self.last_problem and time.time() < end:
                time.sleep(.05)
            self.stopping = True
            self.wake.set()
            self.thread.join(1.)
        left = len(self.pending())
        if left:
            print(f"ledger      - {left} line(s) still wait in {self.outbox}; they are sent the next time")


def start(prov_dir, settings_fn=SETTINGS_FN, busy=None):
    """Make the sender that the settings ask for, and start it.

    Returns
    -------
    OnlineLedger or None
        None if the settings say kind = none, or cannot be used (which
        is printed: a rig that cannot reach its ledger should say so,
        but still run).
    """
    try:
        store = make_store(read_settings(settings_fn))
    except Exception as err:
        print(f"ledger      - PROBLEM: the online ledger is not set up: {err}")
        return None
    if store is None:
        return None
    online = OnlineLedger(prov_dir, store, busy=busy)
    waiting = len(online.pending())
    print(f"ledger      - a copy of every sealed line goes to {store.kind}: {store.describe()}"
          + (f" ({waiting} wait from before)" if waiting else ''))
    online.start()
    return online


def check(ledger_fn, store):
    """Compare a ledger with what is online.

    Returns
    -------
    list of str
        What is wrong, empty if every line is online as it is here and
        nothing is online that is not here.
    """
    problems, names = [], set()
    with open(ledger_fn, 'r', encoding='utf-8', newline='') as file:
        lines = [line for line in file if line.strip()]
    for num, line in enumerate(lines, 1):
        name = object_name(line)
        names.add(name)
        there = store.get(name)
        if there is None:
            problems.append(f"line {num} is not online ({name})")
        elif there.decode('utf-8').strip() != line.strip():
            problems.append(f"line {num} is not the line that is online ({name})")
    hosts = {name.split('/')[0] for name in names}
    for name in store.names():
        if name.split('/')[0] in hosts and name not in names:
            problems.append(f"{name} is online but not in this ledger (was a line removed here?)")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m holocore.ledger_online', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('status', 'send', 'check'))
    parser.add_argument('ledger', nargs='?', default=None,
                        help="for check: the ledger to compare (default: the one in the data folder)")
    parser.add_argument('--settings', default=SETTINGS_FN, help=f"the settings file (default: {SETTINGS_FN})")
    parser.add_argument('--data', default='data', help="the data folder (default: data)")
    args = parser.parse_args(argv)
    prov_dir = os.path.join(args.data, 'provenance')
    settings = read_settings(args.settings)
    try:
        store = make_store(settings)
    except Exception as err:
        print(f"the online ledger is not set up: {err}")
        return 2
    if store is None:
        print(f"no online ledger: [ledger] kind = none in {args.settings}")
        return 0 if args.command == 'status' else 2
    if args.command == 'check':
        problems = check(args.ledger or os.path.join(prov_dir, 'ledger.jsonl'), store)
        for problem in problems:
            print('PROBLEM: ' + problem)
        print("the ledger and its online copy are the same" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    online = OnlineLedger(prov_dir, store)
    waiting = online.pending()
    print(f"{store.kind}: {store.describe()}")
    print(f"{len(waiting)} line(s) wait in {online.outbox}")
    if args.command == 'send' and waiting:
        sent, problem = online.send_all()
        print(f"sent {sent}" + (f", then: {problem}" if problem else ''))
        return 1 if problem else 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
