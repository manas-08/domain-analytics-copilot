"""Deterministic post-generation SQL rules."""

from analytics_copilot.generation.rules import apply_generation_rules


def test_strips_date_binds_when_parameters_are_absent():
    sql = (
        "SELECT s.environment, COUNT(*) AS healthy_checks "
        "FROM Servers s JOIN Health_Checks h ON s.server_id = h.server_id "
        "WHERE h.status = 'Healthy' AND h.check_timestamp >= :start_date "
        "AND h.check_timestamp < :end_date "
        "GROUP BY s.environment ORDER BY s.environment"
    )
    cleaned = apply_generation_rules(sql, "How many healthy health checks does each environment have?")
    assert ":start_date" not in cleaned
    assert ":end_date" not in cleaned
    assert "Healthy" in cleaned
    assert "GROUP BY" in cleaned


def test_strips_unbound_between_date_filters():
    cleaned = apply_generation_rules(
        "SELECT COUNT(*) AS healthy_checks FROM Health_Checks "
        "WHERE status = 'Healthy' AND check_timestamp BETWEEN :start_date AND :end_date",
        "How many healthy checks exist?",
    )
    assert ":start_date" not in cleaned
    assert ":end_date" not in cleaned
    assert "BETWEEN" not in cleaned.upper()
    assert "Healthy" in cleaned


def test_title_cases_lowercase_status_literals():
    cleaned = apply_generation_rules(
        "SELECT incident_id FROM Incidents WHERE status = 'open' ORDER BY incident_id",
        "Return every Open incident id.",
    )
    assert "status = 'Open'" in cleaned
    assert "'open'" not in cleaned


def test_keeps_date_binds_when_parameters_are_supplied():
    sql = (
        "SELECT COUNT(*) AS failed_checks FROM Health_Checks "
        "WHERE status = 'Failed' AND check_timestamp >= :start_date "
        "AND check_timestamp < :end_date"
    )
    cleaned = apply_generation_rules(
        sql,
        "How many failed health checks occurred this month?",
        {
            "start_date": "2026-10-01 00:00:00",
            "end_date": "2026-11-01 00:00:00",
        },
    )
    assert cleaned == sql


def test_narrows_select_star_on_resolved_incidents():
    cleaned = apply_generation_rules(
        "SELECT * FROM Incidents WHERE status = 'Resolved' ORDER BY incident_id",
        "Which incidents are Resolved?",
    )
    assert "SELECT *" not in cleaned.upper().replace(" ", "")
    assert "incident_id" in cleaned
    assert "severity" in cleaned
    assert "Resolved" in cleaned


def test_drops_status_column_on_resolved_incidents():
    cleaned = apply_generation_rules(
        "SELECT incident_id, severity, status FROM Incidents "
        "WHERE status = 'Resolved' ORDER BY incident_id",
        "Which incidents are Resolved?",
    )
    assert "status" not in cleaned.lower().split("where", 1)[0]
    assert "incident_id" in cleaned
    assert "severity" in cleaned


def test_rewrites_high_severity_count_to_incident_rows():
    cleaned = apply_generation_rules(
        "SELECT COUNT(*) AS high_severity_incidents FROM Incidents "
        "WHERE severity = 'High' AND opened_at >= :start_date "
        "AND opened_at < :end_date",
        "Which high severity incidents were opened this month?",
        {
            "start_date": "2026-10-01 00:00:00",
            "end_date": "2026-11-01 00:00:00",
        },
    )
    assert "COUNT" not in cleaned.upper()
    assert "hostname" in cleaned
    assert "incident_id" in cleaned
    assert "High" in cleaned
    assert ":start_date" in cleaned


def test_rewrites_medium_severity_group_count_to_incident_rows():
    cleaned = apply_generation_rules(
        "SELECT s.environment, COUNT(*) AS medium_incidents "
        "FROM Incidents i JOIN Servers s ON s.server_id = i.server_id "
        "WHERE i.severity = 'Medium' GROUP BY s.environment "
        "ORDER BY s.environment",
        "What environment is each Medium severity incident in?",
    )
    assert "COUNT" not in cleaned.upper()
    assert "GROUP BY" not in cleaned.upper()
    assert "incident_id" in cleaned
    assert "environment" in cleaned
    assert "Medium" in cleaned


def test_keeps_how_many_incident_counts():
    sql = (
        "SELECT severity, COUNT(*) AS open_incidents FROM Incidents "
        "WHERE status = 'Open' GROUP BY severity ORDER BY severity"
    )
    cleaned = apply_generation_rules(
        sql,
        "How many open incidents are there for each severity?",
    )
    assert cleaned == sql


def test_rewrites_zero_open_having_count_to_antijoin():
    cleaned = apply_generation_rules(
        "SELECT DISTINCT s.hostname FROM Servers s "
        "LEFT JOIN Incidents i ON s.server_id = i.server_id "
        "WHERE i.status = 'Open' GROUP BY s.hostname "
        "HAVING COUNT(*) = 0 ORDER BY s.hostname",
        "Which hostnames currently have zero Open incidents?",
    )
    assert "HAVING" not in cleaned.upper()
    assert "AND i.status = 'Open'" in cleaned
    assert "incident_id IS NULL" in cleaned


def test_keeps_correct_zero_open_antijoin():
    sql = (
        "SELECT s.hostname FROM Servers s "
        "LEFT JOIN Incidents i ON s.server_id = i.server_id AND i.status = 'Open' "
        "WHERE i.incident_id IS NULL ORDER BY s.hostname"
    )
    cleaned = apply_generation_rules(
        sql,
        "Which hostnames currently have zero Open incidents?",
    )
    assert cleaned == sql


def test_rewrites_raw_top_cpu_row_to_max_limit_one():
    cleaned = apply_generation_rules(
        "SELECT DISTINCT s.hostname FROM Servers s "
        "JOIN Resource_Metrics r ON s.server_id = r.server_id "
        "ORDER BY r.cpu_percent DESC LIMIT 1",
        "Return the single hostname with the highest recorded CPU percent.",
    )
    assert "MAX(r.cpu_percent)" in cleaned
    assert "GROUP BY" in cleaned.upper()
    assert "LIMIT 1" in cleaned.upper()
    assert "hostname" in cleaned.lower()


def test_rewrites_broken_top_disk_without_servers_join():
    cleaned = apply_generation_rules(
        "SELECT hostname FROM Disk_Metrics GROUP BY hostname "
        "ORDER BY SUM(disk_percent) DESC LIMIT 1",
        "Return the single hostname with the highest disk_percent.",
    )
    assert "MAX(d.disk_percent)" in cleaned
    assert "JOIN Disk_Metrics" in cleaned or "JOIN Disk_Metrics".lower() in cleaned.lower()
    assert "Servers" in cleaned
    assert "LIMIT 1" in cleaned.upper()


def test_keeps_per_host_highest_cpu_without_single_limit_rewrite():
    sql = (
        "SELECT s.hostname, MAX(r.cpu_percent) AS max_cpu_percent "
        "FROM Servers s JOIN Resource_Metrics r ON s.server_id = r.server_id "
        "GROUP BY s.hostname ORDER BY max_cpu_percent DESC"
    )
    cleaned = apply_generation_rules(
        sql,
        "What is the highest CPU percent recorded for each server?",
    )
    assert cleaned == sql
