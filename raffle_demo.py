import csv
import secrets
from datetime import datetime

# Read entries
entries = []
with open('demo_entries.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        entries.append(row)

print("[*] Raffle Winner Picker Demo")
print("=" * 50)
print(f"Total entries found: {len(entries)}")
print("=" * 50 + "\n")

# Pick 1 winner + 2 runner-ups using cryptographically secure random
winners_count = 1
runners_up_count = 2
total_to_pick = winners_count + runners_up_count

# Use secrets for cryptographically secure randomness
selected_indices = secrets.SystemRandom().sample(range(len(entries)), total_to_pick)

print("*** WINNER SELECTED! ***\n")

winner_idx = selected_indices[0]
winner = entries[winner_idx]
print(f"Row #{winner_idx + 2}")
print(f"Name:  {winner['name']}")
print(f"Email: {winner['email']}")
print(f"Entry Date: {winner['entry_date']}")
print(f"Comment: \"{winner['comment']}\"")
print()

print("RUNNER-UPS:\n")
for i, idx in enumerate(selected_indices[1:], 1):
    runner = entries[idx]
    print(f"  Runner-up #{i}: {runner['name']} ({runner['email']}) - \"{runner['comment']}\"")

print("\n" + "=" * 50)
print("Selection method: Cryptographically secure (secrets.SystemRandom)")
print(f"Timestamp: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
print("Seed: Not stored (true randomness)")
print("=" * 50)

# Offer next steps
print(f"\nNext options:")
print(f"  - Pick another winner (excluding {winner['name']})")
print(f"  - Export winner details to CSV")
print(f"  - Pick more runner-ups")