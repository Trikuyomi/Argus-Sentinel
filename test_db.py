
from src.database.connection import test_database_connection

result = test_database_connection()

print("\nMYSQL CONNECTION TEST")
print("---------------------")

for key, value in result.items():
    print(f"{key}: {value}")
