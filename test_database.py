
import tempfile
from pathlib import Path

from database import (
    initialize_database,
    save_session,
    get_sessions,
    get_summary
)


# Use a temporary database for testing
with tempfile.TemporaryDirectory() as temp_dir:

    test_db = Path(temp_dir) / "test_fitvision.db"

    # Test 1: Initialize database
    initialize_database(test_db)

    print("Test 1 passed: Database initialized")

    # Test 2: Save webcam session
    session_id = save_session(
        repetitions=10,
        duration_seconds=120,
        source_type="webcam",
        db_path=test_db
    )

    assert session_id == 1

    print("Test 2 passed: Webcam session saved")

    # Test 3: Save video session
    save_session(
        repetitions=8,
        duration_seconds=90,
        source_type="video",
        video_name="test_squats.mp4",
        db_path=test_db
    )

    print("Test 3 passed: Video session saved")

    # Test 4: Retrieve sessions
    sessions = get_sessions(db_path=test_db)

    assert len(sessions) == 2
    assert sessions[0][2] == "video"
    assert sessions[0][4] == 8

    print("Test 4 passed: Sessions retrieved")

    # Test 5: Calculate statistics
    summary = get_summary(db_path=test_db)

    assert summary["total_sessions"] == 2
    assert summary["total_repetitions"] == 18
    assert summary["total_duration"] == 210

    print("Test 5 passed: Statistics calculated")

print("\nAll database tests passed successfully!")
