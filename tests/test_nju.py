from rockclass.data.nju import parse


def test_parse_real_names():
    r = parse("a/b/变10硬绿泥石蓝晶石石英片岩1-3.jpg")
    assert r["section_id"] == "变10硬绿泥石蓝晶石石英片岩1"
    assert r["image_idx"] == 3 and r["type_num"] == 10
    assert parse("a/火1二辉橄榄岩2-8.jpg")["section_id"] == "火1二辉橄榄岩2"
    assert parse("a/沉17亮晶砂屑石灰岩1-9.jpg")["image_idx"] == 9


def test_parse_rejects_other_names():
    assert parse("a/notes.jpg")["section_id"] is None

def test_parse_maps_file_spellings_to_table_spellings():
    assert parse("a/变67夕线石片麻岩2-1.jpg")["section_id"] == "变67矽线石片麻岩2"
    assert parse("a/沉14斑脱岩（膨润土）3-4.jpg")["section_id"] == "沉14斑脱岩3"

def test_lighting_from_image_number():
    assert parse("a/火1二辉橄榄岩1-1.jpg")["modality"] == "PPL"
    assert parse("a/火1二辉橄榄岩1-4.jpg")["stage_angle"] == 30
    assert parse("a/沉17亮晶砂屑石灰岩1-9.jpg")["modality"] == "XPL_gypsum"