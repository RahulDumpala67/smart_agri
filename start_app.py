"""Start helper for the Flask app.

Behavior:
- If DATABASE_URL is set, try to connect to it.
- If connection succeeds, use it.
- If connection fails or DATABASE_URL is not set, fall back to a local SQLite DB
  (sqlite:///smart_agri_local.db) and set the environment variable accordingly.

Run in dry-run mode (default) to just show which DB will be used. To actually
start the Flask app, run with `--run`.

Example:
  # Dry run (default)
  python start_app.py

  # Start server (will call app.run)
  python start_app.py --run
"""

import os
import sys
import time
from sqlalchemy import create_engine


def try_connect(uri, timeout=5.0):
    try:
        engine = create_engine(uri, pool_pre_ping=True)
        # try to connect briefly
        with engine.connect() as conn:
            return True, None
    except Exception as e:
        return False, e


def main():
    env_uri = os.getenv('DATABASE_URL')
    chosen = None
    reason = None

    if env_uri:
        print(f"DATABASE_URL is set. Testing: {env_uri}")
        ok, err = try_connect(env_uri)
        if ok:
            chosen = env_uri
            print("Successfully connected to DATABASE_URL.")
        else:
            reason = f"Failed to connect to DATABASE_URL: {err}"
            print(reason)

    if chosen is None:
        # fallback to local sqlite
        sqlite_uri = 'sqlite:///smart_agri_local.db'
        print(f"Falling back to local SQLite DB: {sqlite_uri}")
        # set for the rest of this process and for app.py when imported
        os.environ['DATABASE_URL'] = sqlite_uri
        chosen = sqlite_uri

    print(f"Using DB URI: {chosen}")

    if '--run' in sys.argv:
        # Import and run the Flask app. Import must occur after DATABASE_URL is set.
        print("Starting Flask app...")
        # Delayed import so app.py reads the correct env var
        from app import app
        # Ensure tables exist
        with app.app_context():
            from app import db
            db.create_all()
        app.run(debug=True)


if __name__ == '__main__':
    main()
