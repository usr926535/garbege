# 检测历史数据库管理（SQLite）
import os
import sqlite3
import json
from datetime import datetime
from typing import List, Dict

_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'detection_history.db'
)


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                detect_time   TEXT    NOT NULL,
                detect_type   TEXT    NOT NULL,
                source        TEXT    DEFAULT '',
                model         TEXT    DEFAULT '',
                total_count   INTEGER DEFAULT 0,
                category_dist TEXT    DEFAULT '{}'
            )
        """)
        conn.commit()


def add_record(detect_type: str, source: str, model: str,
               total_count: int, category_dist: Dict) -> int:
    with _get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO history "
            "(detect_time,detect_type,source,model,total_count,category_dist) "
            "VALUES (?,?,?,?,?,?)",
            (datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
             detect_type, source, model, total_count,
             json.dumps(category_dist, ensure_ascii=False))
        )
        conn.commit()
        return cur.lastrowid


def get_records(detect_type: str = '全部', keyword: str = '') -> List[Dict]:
    sql = "SELECT * FROM history WHERE 1=1"
    params: list = []
    if detect_type != '全部':
        sql += " AND detect_type=?"
        params.append(detect_type)
    if keyword.strip():
        sql += " AND (source LIKE ? OR category_dist LIKE ?)"
        params += [f'%{keyword}%', f'%{keyword}%']
    sql += " ORDER BY id DESC"
    with _get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def delete_all_records():
    with _get_conn() as conn:
        conn.execute("DELETE FROM history")
        conn.commit()
