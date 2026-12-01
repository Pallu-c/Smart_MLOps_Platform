from pathlib import Path
import sqlite3, json
from datetime import datetime, timezone

DB = Path(__file__).resolve().parent.parent / "data" / "neoml.db"
DB.parent.mkdir(parents=True, exist_ok=True)

def get_conn():
    c=sqlite3.connect(DB)
    c.row_factory=sqlite3.Row
    return c

def init_db():
    c=get_conn()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS sensor_readings(
      id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT NOT NULL,
      timestamp TEXT NOT NULL, payload_json TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS models(
      id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT, version TEXT,
      target TEXT, problem_type TEXT, metric_name TEXT, metric_value REAL,
      artifact_path TEXT, baseline_json TEXT, features_json TEXT, created_at TEXT, status TEXT);
    CREATE TABLE IF NOT EXISTS alerts(
      id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, severity TEXT,
      category TEXT, message TEXT);
    CREATE TABLE IF NOT EXISTS retraining_runs(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source TEXT, reason TEXT, previous_model TEXT, new_model TEXT, old_score REAL, new_score REAL, status TEXT);
    CREATE TABLE IF NOT EXISTS lifecycle_runs(
      id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source TEXT,
      dataset_name TEXT, summary_json TEXT);
    """)
    for sql in ['ALTER TABLE models ADD COLUMN baseline_json TEXT','ALTER TABLE models ADD COLUMN features_json TEXT','ALTER TABLE alerts ADD COLUMN source TEXT DEFAULT \'system\'']:
        try: c.execute(sql)
        except sqlite3.OperationalError: pass
    c.commit(); c.close()

def add_alert(severity,category,message,source="system"):
    c=get_conn()
    c.execute("INSERT INTO alerts VALUES(NULL,?,?,?,?,?)",
              (datetime.now(timezone.utc).isoformat(),severity,category,message,source))
    c.commit(); c.close()

def save_sensor(device_id,timestamp,payload):
    c=get_conn()
    c.execute("INSERT INTO sensor_readings VALUES(NULL,?,?,?)",
              (device_id,timestamp,json.dumps(payload)))
    c.commit(); c.close()

def recent_sensors(limit=50):
    c=get_conn()
    rows=c.execute("SELECT * FROM sensor_readings ORDER BY id DESC LIMIT ?",(limit,)).fetchall()
    c.close()
    out=[]
    for r in rows:
        d=dict(r); d["payload"]=json.loads(d.pop("payload_json")); out.append(d)
    return out

def save_model(name,version,target,problem,metric,value,artifact,baseline=None,features=None):
    c=get_conn()
    c.execute("UPDATE models SET status='ARCHIVED' WHERE status='ACTIVE'")
    c.execute("INSERT INTO models(model_name,version,target,problem_type,metric_name,metric_value,artifact_path,baseline_json,features_json,created_at,status) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
      (name,version,target,problem,metric,value,str(artifact),json.dumps(baseline or {}),json.dumps(features or []),datetime.now(timezone.utc).isoformat(),"ACTIVE"))
    mid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
    c.commit(); c.close(); return mid

def latest_model():
    c=get_conn(); r=c.execute("SELECT * FROM models WHERE status='ACTIVE' ORDER BY id DESC LIMIT 1").fetchone()
    c.close()
    if not r: return None
    d=dict(r); d['baseline']=json.loads(d.get('baseline_json') or '{}'); d['features']=json.loads(d.get('features_json') or '[]'); return d

def model_history():
    c=get_conn(); r=c.execute("SELECT * FROM models ORDER BY id DESC LIMIT 20").fetchall()
    c.close(); return [dict(x) for x in r]

def get_alerts(limit=30):
    c=get_conn(); r=c.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?",(limit,)).fetchall()
    c.close(); return [dict(x) for x in r]

def save_lifecycle(source,name,summary):
    c=get_conn()
    c.execute("INSERT INTO lifecycle_runs VALUES(NULL,?,?,?,?)",
      (datetime.now(timezone.utc).isoformat(),source,name,json.dumps(summary)))
    c.commit(); c.close()

init_db()


def lifecycle_history(limit=30):
    c=get_conn(); rows=c.execute('SELECT * FROM lifecycle_runs ORDER BY id DESC LIMIT ?',(limit,)).fetchall(); c.close(); return [dict(x) for x in rows]

def retraining_history(limit=30):
    c=get_conn(); rows=c.execute('SELECT * FROM retraining_runs ORDER BY id DESC LIMIT ?',(limit,)).fetchall(); c.close(); return [dict(x) for x in rows]


def save_retraining(source,reason,previous_model,new_model,old_score,new_score,status):
    c=get_conn(); c.execute('INSERT INTO retraining_runs(created_at,source,reason,previous_model,new_model,old_score,new_score,status) VALUES(?,?,?,?,?,?,?,?)',(datetime.now(timezone.utc).isoformat(),source,reason,previous_model,new_model,old_score,new_score,status)); c.commit(); c.close()


def activate_model(model_id):
    """Atomically activate an existing model artifact and archive the previous champion."""
    c = get_conn()
    try:
        row = c.execute("SELECT * FROM models WHERE id=?", (int(model_id),)).fetchone()
        if not row:
            raise ValueError("Model version was not found.")
        artifact = Path(row["artifact_path"])
        if not artifact.exists():
            raise ValueError("The selected model artifact is missing; refusing to activate it.")
        c.execute("UPDATE models SET status='ARCHIVED' WHERE status='ACTIVE'")
        c.execute("UPDATE models SET status='ACTIVE' WHERE id=?", (int(model_id),))
        c.commit()
        return dict(c.execute("SELECT * FROM models WHERE id=?", (int(model_id),)).fetchone())
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def previous_model():
    c = get_conn()
    rows = c.execute("SELECT id, artifact_path FROM models WHERE status!='ACTIVE' ORDER BY id DESC").fetchall()
    c.close()
    for row in rows:
        if Path(row["artifact_path"]).exists():
            return int(row["id"])
    return None


def next_model_version():
    c = get_conn()
    row = c.execute("SELECT version FROM models ORDER BY id DESC LIMIT 1").fetchone()
    c.close()
    if not row or not row["version"]:
        return "v1.0"
    try:
        parts = str(row["version"]).lstrip("vV").split(".")
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return f"v{major}.{minor + 1}"
    except Exception:
        return "v1.0"
