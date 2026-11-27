from nse_agent import secret_store as S


def test_key_roundtrip_is_encrypted_and_removable(tmp_path):
    p = tmp_path / "k.dat"
    S.save_key("  my-secret-consumer-key  ", p)
    assert b"my-secret" not in p.read_bytes()            # not stored as plain text
    assert S.has_key(p) and S.load_key(p) == "my-secret-consumer-key"
    assert S.forget_key(p) is True and not S.has_key(p) and S.load_key(p) is None
