"""Read historical TF fields while exposing canonical TA terminology."""


def canonical_result(record: dict) -> dict:
    """Return TA field names; explicit TA values (including None) take precedence."""
    result = {key: value for key, value in record.items() if not key.startswith("tf_")}
    for key, value in record.items():
        if key.startswith("tf_"):
            result.setdefault("ta_" + key[3:], value)
    return result


def task_advancement_rubric(rubric: dict) -> dict:
    """Accept current task_advancement and historical task_fulfillment rubrics."""
    return rubric["task_advancement"] if "task_advancement" in rubric else rubric.get("task_fulfillment", {})
