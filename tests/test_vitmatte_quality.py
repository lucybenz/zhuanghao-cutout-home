from matting_studio.vitmatte_refine import VitMatteRefiner


def test_hair_priority_refine_config_is_wider_and_larger_than_standard():
    standard = VitMatteRefiner.preset_config("hair_detail")
    hair_priority = VitMatteRefiner.preset_config("hair_priority")

    assert hair_priority.band_ratio > standard.band_ratio
    assert hair_priority.max_matte_edge > standard.max_matte_edge
