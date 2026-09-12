import sqlite3
from datetime import datetime

DATABASE_NAME = "predictions.db"

def create_database():
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            air_temperature REAL,
            process_temperature REAL,
            rotational_speed REAL,
            torque REAL,
            tool_wear REAL,
            failure_probability REAL,
            threshold REAL,
            machine_status TEXT,
            risk_level TEXT,
            health_score REAL,
            health_status TEXT,
            recommendation TEXT
        )
    """)

    connection.commit()
    connection.close()

def save_prediction(result):
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            timestamp,
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear,
            failure_probability,
            threshold,
            machine_status,
            risk_level,
            health_score,
            health_status,
            recommendation
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        result["Air temperature [K]"],
        result["Process temperature [K]"],
        result["Rotational speed [rpm]"],
        result["Torque [Nm]"],
        result["Tool wear [min]"],
        result["failure_probability"],
        result["threshold"],
        result["machine_status"],
        result["risk_level"],
        result["health_score"],
        result["health_status"],
        result["recommendation"]
    ))

    connection.commit()
    connection.close()

def get_predictions():
    connection = sqlite3.connect(DATABASE_NAME)

    query = """
        SELECT
            timestamp,
            air_temperature AS "Air temperature [K]",
            process_temperature AS "Process temperature [K]",
            rotational_speed AS "Rotational speed [rpm]",
            torque AS "Torque [Nm]",
            tool_wear AS "Tool wear [min]",
            failure_probability,
            threshold,
            machine_status,
            risk_level,
            health_score,
            health_status,
            recommendation
        FROM predictions
        ORDER BY id DESC
    """

    rows = connection.execute(query).fetchall()
    columns = [description[0] for description in connection.execute(query).description]

    connection.close()

    return [dict(zip(columns, row)) for row in rows]

def clear_predictions():
    connection = sqlite3.connect(DATABASE_NAME)
    connection.execute("DELETE FROM predictions")
    connection.commit()
    connection.close()
