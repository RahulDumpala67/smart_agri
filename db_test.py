from sqlalchemy import create_engine
import traceback
import os

# Prefer DATABASE_URL from environment; fall back to the local encoded URI.
FALLBACK_URI = 'mysql+mysqlconnector://root:Rahul%40137@localhost/smart_agri_db'
URI = os.getenv('DATABASE_URL', FALLBACK_URI)

def main():
    print("Testing database connection using SQLAlchemy...")
    print("Using URI from environment" if 'DATABASE_URL' in os.environ else "Using fallback URI from file")
    print(f"URI: {URI}")
    engine = create_engine(URI, echo=False, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            print("Connected OK")
            # Optionally run a simple query
            res = conn.execute("SELECT 1")
            print("Query result:", res.scalar())
    except Exception:
        traceback.print_exc()


if __name__ == '__main__':
    main()
