import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.mineru_config import mineru_config

api_token = mineru_config.api_token
base_url = mineru_config.base_url

print(api_token)
print(base_url)
