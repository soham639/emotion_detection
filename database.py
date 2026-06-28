import sqlite3

conn = sqlite3.connect("users.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS baseline(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT,
    baseline_emotion TEXT,
    overall_mood TEXT,
    average_stress REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()

conn.close()

print("Database initialized successfully")