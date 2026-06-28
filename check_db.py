import sqlite3

conn = sqlite3.connect("users.db")

cursor = conn.cursor()

cursor.execute("SELECT * FROM baseline")

rows = cursor.fetchall()

print("\nStored Baselines:\n")

for row in rows:
    print(row)

conn.close()