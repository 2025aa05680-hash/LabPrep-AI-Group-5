
import sqlite3
import json

from pathlib import Path
from contextlib import contextmanager

from src.session_state import SessionState


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DB = ROOT / "data" / "lab_assistant.db"


class ConversationDatabase:

    def __init__(self, db_path=None):

        self.db_path = Path(
            db_path if db_path is not None else DEFAULT_DB
        )

        self.db_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        self.initialize()


    @contextmanager
    def connect(self):

        connection = sqlite3.connect(
            str(self.db_path)
        )

        connection.row_factory = sqlite3.Row

        connection.execute("PRAGMA foreign_keys = ON")

        try:

            yield connection
            connection.commit()

        except Exception:

            connection.rollback()
            raise

        finally:

            connection.close()


    def initialize(self):

        with self.connect() as conn:

            conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(session_id)
                        REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS dialogue_state (
                    session_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(session_id)
                        REFERENCES sessions(session_id)
                );
            """)


    def create_session(self, session_id):

        with self.connect() as conn:

            conn.execute(
                """
                INSERT OR IGNORE INTO sessions(session_id)
                VALUES (?)
                """,
                (session_id,)
            )


    def save_state(self, state):

        self.create_session(state.session_id)

        with self.connect() as conn:

            conn.execute(
                """
                INSERT INTO dialogue_state(
                    session_id, state_json
                )
                VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    state.session_id,
                    json.dumps(state.to_dict())
                )
            )


    def load_state(self, session_id):

        self.create_session(session_id)

        with self.connect() as conn:

            row = conn.execute(
                """
                SELECT state_json
                FROM dialogue_state
                WHERE session_id = ?
                """,
                (session_id,)
            ).fetchone()

        if row is None:

            state = SessionState(session_id)
            self.save_state(state)

            return state

        return SessionState.from_dict(
            json.loads(row["state_json"])
        )


    def add_message(self, session_id, role, content):

        self.create_session(session_id)

        with self.connect() as conn:

            conn.execute(
                """
                INSERT INTO messages(
                    session_id, role, content
                )
                VALUES (?, ?, ?)
                """,
                (session_id, role, content)
            )


    def get_history(self, session_id):

        with self.connect() as conn:

            rows = conn.execute(
                """
                SELECT role, content, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY message_id
                """,
                (session_id,)
            ).fetchall()

        return [dict(row) for row in rows]
