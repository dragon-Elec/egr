"""Nested fixture: exercises path separators and a second file."""


def lantern_state(watts: int) -> str:
    """Classify a lantern by power draw."""
    if watts <= 0:
        raise ValueError("a lantern draws power")
    match watts:
        case value if value < 10:
            return "wick"
        case value if value < 100:
            return "mantle"
        case _:
            return "arc"


def keeper_schedule(hours: int) -> list[int]:
    return [index * hours for index in range(4)]
