"""Structural intent checks for plausible-wrong SQL."""

from analytics_copilot.generation.intent import intent_errors, result_intent_errors


def test_flags_broken_zero_open_having_pattern():
    errors = intent_errors(
        "SELECT DISTINCT s.hostname FROM Servers s "
        "LEFT JOIN Incidents i ON s.server_id = i.server_id "
        "WHERE i.status = 'Open' GROUP BY s.hostname HAVING COUNT(*) = 0",
        "Which hostnames currently have zero Open incidents?",
    )
    assert errors
    assert any("anti-join" in error.lower() or "left join" in error.lower() for error in errors)


def test_accepts_zero_open_antijoin():
    errors = intent_errors(
        "SELECT s.hostname FROM Servers s "
        "LEFT JOIN Incidents i ON s.server_id = i.server_id AND i.status = 'Open' "
        "WHERE i.incident_id IS NULL ORDER BY s.hostname",
        "Which hostnames currently have zero Open incidents?",
    )
    assert errors == ()


def test_flags_raw_top_cpu_without_max():
    errors = intent_errors(
        "SELECT DISTINCT s.hostname FROM Servers s "
        "JOIN Resource_Metrics r ON s.server_id = r.server_id "
        "ORDER BY r.cpu_percent DESC LIMIT 1",
        "Return the single hostname with the highest recorded CPU percent.",
    )
    assert errors
    assert any("MAX(cpu_percent)" in error for error in errors)


def test_flags_broken_top_disk_without_join():
    errors = intent_errors(
        "SELECT hostname FROM Disk_Metrics GROUP BY hostname "
        "ORDER BY SUM(disk_percent) DESC LIMIT 1",
        "Return the single hostname with the highest disk_percent.",
    )
    assert errors
    assert any("disk" in error.lower() for error in errors)


def test_accepts_max_cpu_limit_one():
    errors = intent_errors(
        "SELECT s.hostname, MAX(r.cpu_percent) AS max_cpu_percent "
        "FROM Servers s JOIN Resource_Metrics r ON s.server_id = r.server_id "
        "GROUP BY s.hostname ORDER BY max_cpu_percent DESC LIMIT 1",
        "Return the single hostname with the highest recorded CPU percent.",
    )
    assert errors == ()


def test_result_shape_rejects_multi_row_for_single_ask():
    errors = result_intent_errors(
        "Return the single hostname with the highest recorded CPU percent.",
        ("hostname",),
        (("server-A",), ("server-B",)),
    )
    assert errors
    assert any("single result" in error for error in errors)


def test_result_shape_allows_grouped_how_many():
    errors = result_intent_errors(
        "How many Open incidents exist for each severity?",
        ("severity", "open_incidents"),
        (("High", 2), ("Medium", 1)),
    )
    assert errors == ()
