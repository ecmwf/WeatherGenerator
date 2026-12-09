from weathergen.readers_extra.registry import get_extra_reader


def test_get_extra_reader_anemoi_operan():
    reader = get_extra_reader("anemoi_operan")

    assert reader.__name__ == "DataReaderAnemoiOperan"


def test_get_extra_reader_unknown():
    assert get_extra_reader("unknown_stream_type") is None
