import os
import pandas as pd
from sqlalchemy import create_engine

# 1. Connect to your local PostgreSQL database
DB_USER = "postgres"
DB_PASS = os.getenv("DB_PASS", "your_password_here")
DB_HOST = "localhost"
DB_PORT = "5433"
DB_NAME = "olist_db"

engine = create_engine(f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}")

# 2. Loop through every CSV in data/raw/ and upload it as a SQL table
raw_folder = "data/raw"

for file in os.listdir(raw_folder):
    if file.endswith(".csv"):
        # Clean filename to use as table name (e.g., 'olist_orders_dataset')
        table_name = file.replace(".csv", "")
        file_path = os.path.join(raw_folder, file)
        
        print(f"Loading {table_name}...")
        df = pd.read_csv(file_path)
        df.to_sql(table_name, engine, if_exists="replace", index=False)
        print(f"Done: {len(df)} rows loaded into '{table_name}'.")

print("All 9 tables loaded successfully!")
