from PIL import Image
from roomtwin.blend.compare import sheet


def test_a_sheet_keeps_every_picture_and_its_shape(tmp_path):
    C = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]; F = []
    for i, (c, s) in enumerate(zip(C, ((300, 200), (200, 300), (640, 360), (640, 360)))): f = tmp_path / f"{i}_x.png"; Image.new("RGB", s, c).save(f); F.append(str(f))
    sheet(F, tmp_path / "s.png", width=1000, row=200); S = Image.open(tmp_path / "s.png").convert("RGB"); assert S.width == 1000
    n = {c: k for k, c in S.getcolors(1 << 20)}; assert all(n.get(c, 0) > 10000 for c in C)
