import json

from wuziqi_detector.vision.profile import BoardProfile, get_board_profile, list_board_profiles


def test_list_board_profiles_returns_all_profiles():
    assert list_board_profiles() == [
        "qq_platform",
        "wechat_small_program_1",
        "wechat_small_program_2",
    ]


def test_get_board_profile_loads_profile_data(tmp_path, monkeypatch):
    profiles_dir = tmp_path / "profiles"
    qq_dir = profiles_dir / "qq_platform"
    qq_dir.mkdir(parents=True)
    (qq_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": "qq_platform",
                "display_name": "QQ Platform",
                "board_quad_file": "board_quad.json",
                "grid_size": 15,
                "patch_radius_ratio": 0.34,
                "black_dark_ratio_threshold": 0.42,
                "black_mean_threshold": 125.0,
                "white_bright_ratio_threshold": 0.50,
                "white_mean_threshold": 212.0,
                "obstruction_saturation": 130,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (qq_dir / "board_quad.json").write_text(
        json.dumps({"quad": [[45.0, 42.0], [1033.0, 42.0], [1033.0, 1030.0], [45.0, 1030.0]]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("WUZIQI_BOARD_PROFILES_DIR", str(profiles_dir))

    profile = get_board_profile("qq_platform")

    assert isinstance(profile, BoardProfile)
    assert profile.name == "qq_platform"
    assert profile.display_name == "QQ Platform"
    assert profile.board_quad_path == qq_dir / "board_quad.json"
    assert profile.grid_size == 15
    assert profile.white_bright_ratio_threshold == 0.50
    assert profile.white_mean_threshold == 212.0
