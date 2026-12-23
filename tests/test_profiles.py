import json

from pickperfect import profiles, style


def test_profiles_pack_and_checklist(tmp_path, monkeypatch):
    monkeypatch.setenv("PICKPERFECT_DATA", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "style_model.npz").write_bytes(b"old taste")
    p = profiles.create("Ravi Studio", "Sony")
    assert profiles.active().camera_brand == "Sony"
    assert style.data_dir() == profiles.profile_dir(p)
    assert (style.data_dir() / "style_model.npz").read_bytes() == b"old taste"   # first profile keeps old learning
    (style.data_dir() / "second_ai.json").write_text(json.dumps({"enabled": True, "url": "http://x", "key_blob": "dpapi:SECRET"}))
    pack = profiles.export_pack(p, tmp_path / "ravi")
    assert pack.suffix == ".ppk"
    q = profiles.import_pack(pack)
    assert q.name == "Ravi Studio (2)" and profiles.active().slug == q.slug
    ai = json.loads((style.data_dir() / "second_ai.json").read_text())
    assert ai["url"] == "http://x" and ai["key_blob"] == ""                     # keys never travel
    steps = dict((s, done) for s, done, _ in profiles.setup_checklist())
    assert steps["Photographer profile with camera brand"] and steps["Teach me: their own keeps and rejects"]
    profiles.set_active(None)
    assert style.data_dir() == tmp_path / "data"
