import json
with open("data/profiles.json", encoding="utf-8") as f:
    profiles = json.loads(f.read())
print(profiles)