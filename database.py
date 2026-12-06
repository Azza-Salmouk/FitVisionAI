
import sqlite3
from pathlib import Path
from datetime import datetime


# Database location
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "fitvision.db"


def get_connection(db_path=DB_PATH):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)

    return connection


def initialize_database(db_path=DB_PATH):

    connection = get_connection(db_path)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workout_sessions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            exercise TEXT NOT NULL,

            source_type TEXT NOT NULL,

            video_name TEXT,

            repetitions INTEGER NOT NULL,

            duration_seconds REAL NOT NULL,

            created_at TEXT NOT NULL

        )
    """)

    connection.commit()
    connection.close()


def save_session(
    repetitions,
    duration_seconds,
    source_type,
    video_name=None,
    exercise="Squat",
    db_path=DB_PATH
):

    if source_type not in ("webcam", "video"):
        raise ValueError("Invalid source type")

    if repetitions < 0 or duration_seconds < 0:
        raise ValueError("Invalid session values")

    connection = get_connection(db_path)

    cursor = connection.cursor()

    created_at = datetime.now().isoformat(
        timespec="seconds"
    )

    cursor.execute("""
        INSERT INTO workout_sessions (
            exercise,
            source_type,
            video_name,
            repetitions,
            duration_seconds,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        exercise,
        source_type,
        video_name,
        repetitions,
        duration_seconds,
        created_at
    ))

    connection.commit()

    session_id = cursor.lastrowid

    connection.close()

    return session_id


def get_sessions(limit=20, db_path=DB_PATH):

    connection = get_connection(db_path)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            id,
            exercise,
            source_type,
            video_name,
            repetitions,
            duration_seconds,
            created_at

        FROM workout_sessions

        ORDER BY id DESC

        LIMIT ?
    """, (limit,))

    sessions = cursor.fetchall()

    connection.close()

    return sessions


def get_summary(db_path=DB_PATH):

    connection = get_connection(db_path)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            COUNT(*),
            COALESCE(SUM(repetitions), 0),
            COALESCE(SUM(duration_seconds), 0)

        FROM workout_sessions
    """)

    summary = cursor.fetchone()

    connection.close()

    return {
        "total_sessions": summary[0],
        "total_repetitions": summary[1],
        "total_duration": summary[2]
    }


def get_exercise_summary(db_path=DB_PATH):
    """Return workout statistics grouped by exercise."""

    connection = get_connection(db_path)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            exercise,
            COUNT(*) AS sessions,
            COALESCE(SUM(repetitions), 0) AS repetitions,
            COALESCE(SUM(duration_seconds), 0) AS duration
        FROM workout_sessions
        GROUP BY exercise
        ORDER BY repetitions DESC
    """)

    rows = cursor.fetchall()
    connection.close()

    return [
        {
            "exercise": row[0],
            "sessions": row[1],
            "repetitions": row[2],
            "duration": row[3]
        }
        for row in rows
    ]


def get_daily_progress(days=7, db_path=DB_PATH):
    """Return daily workout statistics for the last N days."""

    from datetime import timedelta

    if days < 1:
        raise ValueError("days must be at least 1")

    today = datetime.now().date()
    start_date = today - timedelta(days=days - 1)

    connection = get_connection(db_path)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            date(created_at),
            COUNT(*),
            COALESCE(SUM(repetitions), 0),
            COALESCE(SUM(duration_seconds), 0)
        FROM workout_sessions
        WHERE date(created_at) >= ?
          AND date(created_at) <= ?
        GROUP BY date(created_at)
        ORDER BY date(created_at)
    """, (start_date.isoformat(), today.isoformat()))

    rows = cursor.fetchall()
    connection.close()

    daily_data = {
        row[0]: {
            "sessions": row[1],
            "repetitions": row[2],
            "duration": row[3]
        }
        for row in rows
    }

    result = []

    for i in range(days):
        current_date = start_date + timedelta(days=i)
        date_key = current_date.isoformat()

        result.append({
            "date": date_key,
            "sessions": daily_data.get(date_key, {}).get("sessions", 0),
            "repetitions": daily_data.get(date_key, {}).get("repetitions", 0),
            "duration": daily_data.get(date_key, {}).get("duration", 0)
        })

    return result
