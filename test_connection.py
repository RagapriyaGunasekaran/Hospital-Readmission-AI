from sqlalchemy import create_engine, text

engine = create_engine("postgresql://postgres:ragavi!21@localhost:5432/hospital_readmission")

with engine.connect() as conn:
    result = conn.execute(text("SELECT version();"))
    print(result.fetchone())