from gapmap import imagery


def test_env_value_reads_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ESRI_API_KEY", raising=False)
    f = tmp_path / ".env"
    f.write_text("# comment\nOPENCELLID_TOKEN=abc\nESRI_API_KEY = 'xyz'\n", encoding="utf-8")
    assert imagery.env_value("ESRI_API_KEY", f) == "xyz"
    assert imagery.env_value("MISSING", f) is None
    assert imagery.env_value("ESRI_API_KEY", tmp_path / "none.env") is None


def test_environment_wins_over_env_file(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("ESRI_API_KEY=from_file\n", encoding="utf-8")
    monkeypatch.setenv("ESRI_API_KEY", "from_env")
    assert imagery.env_value("ESRI_API_KEY", f) == "from_env"


def test_satellite_falls_back_to_eox_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ESRI_API_KEY", raising=False)
    src = imagery.satellite(tmp_path / "none.env")
    assert src["provider"] == "eox"
    assert src["tiles"] == [imagery.EOX_TILES] and src["maxzoom"] == 14
    assert "EOxCloudless" in src["attribution"]


def test_satellite_uses_esri_with_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ESRI_API_KEY", raising=False)
    f = tmp_path / ".env"
    f.write_text("ESRI_API_KEY=k123\n", encoding="utf-8")
    src = imagery.satellite(f)
    assert src["provider"] == "esri"
    assert src["tiles"] == [imagery.ESRI_TILES + "?token=k123"]
    assert "{z}/{y}/{x}" in src["tiles"][0] and src["maxzoom"] == 18
    assert "Powered by" in src["attribution"] and "Esri" in src["attribution"]
