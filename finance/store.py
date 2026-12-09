"""Owner-scoped SQLite persistence. Sensitive record payloads use Fernet."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
from cryptography.fernet import Fernet
from .domain import CATEGORIES, normalize


class Store:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        key_path = self.directory / 'encryption.key'
        if not key_path.exists():
            if (self.directory / 'workspace.sqlite3').exists():
                raise ValueError('The database exists but its encryption key is missing. Restore the original key from your backup.')
            try:
                temporary = self.directory / ('key_' + secrets.token_hex(12))
                with open(temporary, 'xb') as f: f.write(Fernet.generate_key())
                temporary.chmod(0o600)
                try: os.link(temporary, key_path)
                except FileExistsError: pass
                finally: temporary.unlink(missing_ok=True)
            except OSError:
                if not key_path.exists(): raise
        self.key = key_path.read_bytes()
        self.cipher = Fernet(self.key)
        self.path = self.directory / 'workspace.sqlite3'
        with self.db() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS users (
              id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, salt BLOB NOT NULL,
              password_hash BLOB NOT NULL, failures INTEGER DEFAULT 0, locked_until REAL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS records (
              id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES users(id), kind TEXT NOT NULL,
              fingerprint TEXT NOT NULL, payload BLOB NOT NULL,
              UNIQUE(owner,kind,fingerprint));
            CREATE INDEX IF NOT EXISTS records_owner ON records(owner,kind);
            CREATE TABLE IF NOT EXISTS links (
              owner TEXT NOT NULL REFERENCES users(id), receipt TEXT UNIQUE NOT NULL REFERENCES records(id),
              transaction_id TEXT UNIQUE NOT NULL REFERENCES records(id), PRIMARY KEY(owner,receipt));
            CREATE TABLE IF NOT EXISTS shared_rules (
              id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES users(id), merchant TEXT NOT NULL,
              category TEXT NOT NULL, subcategory TEXT NOT NULL, approved INTEGER NOT NULL DEFAULT 0,
              UNIQUE(owner,merchant));
            ''')
        self.path.chmod(0o600)

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys=ON')
        connection.execute('PRAGMA journal_mode=WAL')
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally: connection.close()

    def encrypt(self, data):
        return self.cipher.encrypt(json.dumps(data, ensure_ascii=False, allow_nan=False).encode())

    def decrypt(self, data): return json.loads(self.cipher.decrypt(data))

    def fingerprint(self, data):
        return hmac.new(self.key, json.dumps(data, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def password_hash(password, salt):
        return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)

    def register(self, username, password):
        username = username.strip().lower()
        if not re.fullmatch(r'[a-z0-9_.-]{3,40}', username): raise ValueError('Use 3–40 letters, numbers, dots, underscores, or hyphens.')
        if not 12 <= len(password) <= 256: raise ValueError('Use a password of 12–256 characters.')
        uid, salt = secrets.token_hex(16), secrets.token_bytes(16)
        try:
            with self.db() as db:
                db.execute('INSERT INTO users(id,username,salt,password_hash) VALUES(?,?,?,?)',
                           (uid, username, salt, self.password_hash(password, salt)))
        except sqlite3.IntegrityError as exc: raise ValueError('This username is unavailable.') from exc
        return uid

    def login(self, username, password):
        with self.db() as db:
            row = db.execute('SELECT * FROM users WHERE username=?', (username.strip().lower(),)).fetchone()
            if not row:
                self.password_hash(password[:256], b'constant-dummy!!')
                return None
            if row['locked_until'] > time.time(): return None
            if hmac.compare_digest(self.password_hash(password[:256], row['salt']), row['password_hash']):
                db.execute('UPDATE users SET failures=0, locked_until=0 WHERE id=?', (row['id'],))
                return row['id']
            failures = row['failures'] + 1
            db.execute('UPDATE users SET failures=?,locked_until=? WHERE id=?',
                       (failures, time.time() + 300 if failures >= 5 else 0, row['id']))
        return None

    def put(self, owner, kind, payload, fingerprint=None):
        rid = secrets.token_hex(16)
        fingerprint = fingerprint or rid
        with self.db() as db:
            result = db.execute('INSERT OR IGNORE INTO records VALUES(?,?,?,?,?)',
                                (rid, owner, kind, fingerprint, self.encrypt(payload)))
            if result.rowcount: return rid, True
            old = db.execute('SELECT id FROM records WHERE owner=? AND kind=? AND fingerprint=?',
                             (owner, kind, fingerprint)).fetchone()
            return old['id'], False

    def list(self, owner, kind):
        with self.db() as db:
            rows = db.execute('SELECT id,payload FROM records WHERE owner=? AND kind=? ORDER BY rowid', (owner, kind)).fetchall()
        return [dict(self.decrypt(row['payload']), id=row['id']) for row in rows]

    def get(self, owner, kind, rid):
        with self.db() as db:
            row = db.execute('SELECT payload FROM records WHERE owner=? AND kind=? AND id=?', (owner, kind, rid)).fetchone()
        if row is None: raise ValueError('Record not found in this workspace.')
        return dict(self.decrypt(row['payload']), id=rid)

    def update_many(self, owner, kind, rows):
        with self.db() as db:
            for row in rows:
                if kind in ['transaction', 'receipt']:
                    column = 'transaction_id' if kind == 'transaction' else 'receipt'
                    link = db.execute(f'SELECT receipt,transaction_id FROM links WHERE owner=? AND {column}=?', (owner,row['id'])).fetchone()
                    if link:
                        other_id = link['receipt'] if kind == 'transaction' else link['transaction_id']
                        other = db.execute('SELECT payload FROM records WHERE owner=? AND id=?', (owner,other_id)).fetchone()
                        other = self.decrypt(other['payload'])
                        t,r = (row,other) if kind == 'transaction' else (other,row)
                        if t['kind']!='expense' or t['status']!='active' or t['currency']!=r['currency'] or -t['amount_cents']!=r['total_cents']:
                            raise ValueError('Unlink this receipt and bank charge before changing their total, currency, type, or exclusion status.')
                payload = {k:v for k,v in row.items() if k != 'id'}
                result = db.execute('UPDATE records SET payload=? WHERE owner=? AND kind=? AND id=?',
                                    (self.encrypt(payload), owner, kind, row['id']))
                if result.rowcount != 1: raise ValueError('Record not found in this workspace.')

    def settings(self, owner):
        rows = self.list(owner, 'settings')
        return rows[0] if rows else {'categories': CATEGORIES, 'use_shared': False}

    def save_settings(self, owner, settings):
        _, created = self.put(owner, 'settings', settings, 'settings')
        if not created:
            row = self.list(owner, 'settings')[0]
            self.update_many(owner, 'settings', [dict(settings, id=row['id'])])

    def upsert_named(self, owner, kind, name, payload):
        fp = self.fingerprint([kind, name])
        rid, created = self.put(owner, kind, payload, fp)
        if not created: self.update_many(owner, kind, [dict(payload, id=rid)])

    def link(self, owner, receipt_id, transaction_id):
        receipt = self.get(owner, 'receipt', receipt_id)
        transaction = self.get(owner, 'transaction', transaction_id)
        if transaction['kind'] != 'expense' or transaction['status'] != 'active':
            raise ValueError('Link a receipt to an active expense.')
        if receipt['currency'] != transaction['currency'] or receipt['total_cents'] != -transaction['amount_cents']:
            raise ValueError('Receipt and bank charge must have the same currency and exact total. Correct the amounts before linking.')
        try:
            with self.db() as db: db.execute('INSERT INTO links VALUES(?,?,?)', (owner, receipt_id, transaction_id))
        except sqlite3.IntegrityError as exc: raise ValueError('This receipt or transaction already has a match. Unlink it first.') from exc

    def links(self, owner):
        with self.db() as db: return [dict(r) for r in db.execute('SELECT * FROM links WHERE owner=?', (owner,))]

    def unlink(self, owner, receipt_id):
        with self.db() as db: db.execute('DELETE FROM links WHERE owner=? AND receipt=?', (owner, receipt_id))

    def share(self, owner, merchant, category, subcategory=''):
        merchant = normalize(merchant)[:100]
        if not merchant: raise ValueError('Enter a merchant name.')
        with self.db() as db:
            db.execute('INSERT INTO shared_rules VALUES(?,?,?,?,?,0) ON CONFLICT(owner,merchant) DO UPDATE SET category=excluded.category, subcategory=excluded.subcategory, approved=0',
                       (secrets.token_hex(16), owner, merchant, category, subcategory))

    def shared(self, owner, admin=False):
        with self.db() as db:
            if admin:
                user = db.execute('SELECT username FROM users WHERE id=?', (owner,)).fetchone()
                if not user or user['username'] != os.environ.get('FINANCE_ADMIN_USER', '').lower():
                    raise ValueError('Administrator access is required.')
                rows = db.execute('SELECT id,merchant,category,subcategory,approved FROM shared_rules').fetchall()
            else: rows = db.execute('SELECT id,merchant,category,subcategory,approved FROM shared_rules WHERE owner=?', (owner,)).fetchall()
        return [dict(r) for r in rows]

    def approved_rules(self):
        with self.db() as db:
            rows = db.execute('SELECT merchant,category,subcategory FROM shared_rules WHERE approved=1').fetchall()
        by_merchant = {}
        for row in rows: by_merchant.setdefault(row['merchant'], set()).add((row['category'], row['subcategory']))
        return {m:next(iter(labels)) for m, labels in by_merchant.items() if len(labels) == 1}

    def moderate(self, admin_owner, rule_id, approve):
        with self.db() as db:
            user = db.execute('SELECT username FROM users WHERE id=?', (admin_owner,)).fetchone()
            if not user or user['username'] != os.environ.get('FINANCE_ADMIN_USER', '').lower():
                raise ValueError('Administrator access is required.')
            db.execute('UPDATE shared_rules SET approved=? WHERE id=?', (int(approve), rule_id))

    def revoke_share(self, owner, rule_id):
        with self.db() as db: db.execute('DELETE FROM shared_rules WHERE owner=? AND id=?', (owner, rule_id))
