from snowflake_db import test_connection

try:
    df = test_connection()
    print("Snowflake connection successful.")
    print(df)
except Exception as e:
    print("Snowflake connection failed.")
    print(e)