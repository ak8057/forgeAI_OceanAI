from sqlalchemy import create_engine, text

from app.main import _migrate_evaluation_coverage_columns


def test_existing_evaluation_set_rows_survive_coverage_schema_migration(tmp_path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    try:
        with engine.begin() as connection:
            connection.execute(text(
                "CREATE TABLE evaluation_sets ("
                "evaluation_set_id TEXT PRIMARY KEY, "
                "status TEXT NOT NULL, "
                "total_cases INTEGER NOT NULL)"
            ))
            connection.execute(text(
                "INSERT INTO evaluation_sets (evaluation_set_id, status, total_cases) "
                "VALUES ('existing-set', 'COMPLETED', 20)"
            ))

        _migrate_evaluation_coverage_columns(engine)

        with engine.connect() as connection:
            row = connection.execute(text(
                "SELECT evaluation_set_id, status, total_cases, required_topics_json, "
                "covered_topics_json, missing_topics_json, coverage_percentage, validation_status "
                "FROM evaluation_sets WHERE evaluation_set_id='existing-set'"
            )).one()

        assert row.evaluation_set_id == "existing-set"
        assert row.status == "COMPLETED"
        assert row.total_cases == 20
        assert row.required_topics_json == "[]"
        assert row.covered_topics_json == "[]"
        assert row.missing_topics_json == "[]"
        assert row.coverage_percentage == 0
        assert row.validation_status == "NOT_EVALUATED"
    finally:
        engine.dispose()
