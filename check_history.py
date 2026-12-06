
from database import get_sessions, get_summary

print("\n========== WORKOUT HISTORY ==========\n")

sessions = get_sessions(limit=20)

for session in sessions:

    print(f"Session ID: {session[0]}")
    print(f"Exercise: {session[1]}")
    print(f"Source: {session[2]}")
    print(f"Video: {session[3]}")
    print(f"Repetitions: {session[4]}")
    print(f"Duration: {session[5]:.2f} seconds")
    print(f"Date: {session[6]}")

    print("------------------------------------")

print("\n========== GLOBAL STATISTICS ==========\n")

summary = get_summary()

print("Total sessions:", summary["total_sessions"])
print("Total squats:", summary["total_repetitions"])
print(
    "Total duration:",
    round(summary["total_duration"], 2),
    "seconds"
)
