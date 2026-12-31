"""Speaker colours, readable as text (contrast >= 4.5) on light and on dark backgrounds."""

LIGHT = ["#1d63b8", "#c0362c", "#22783a", "#7d4bb3", "#a65300", "#0b7285", "#b4307f",
         "#7a4a3a", "#6b6a00", "#5c666b"]
DARK = ["#74aef5", "#f58b80", "#74cb87", "#c1a0ee", "#f0a65c", "#58c5d8", "#f08cc4",
        "#cfa392", "#cbc95c", "#a5b0b4"]


def speaker_color(speaker_id: str | None) -> str:
    from transcribe.gui.theme import is_dark

    palette = DARK if is_dark() else LIGHT
    if not speaker_id or not speaker_id[1:].isdigit():
        return palette[-1]
    return palette[(int(speaker_id[1:]) - 1) % len(palette)]
