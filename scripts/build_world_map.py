"""Builds src/panovist/world.json, the outlines of the "World" page, from Natural Earth (public domain).

    python scripts/build_world_map.py ne_50m_admin_0_countries.geojson src/panovist/world.json

Source: https://github.com/nvkelso/natural-earth-vector, tag v5.1.2, geojson/ne_50m_admin_0_countries.geojson.
The countries are those of ISO 3166-1, which is what the events carry:
- the overseas departments leave France, and Svalbard leaves Norway, for their own codes;
- Crimea goes with Ukraine, as in the events and at the United Nations (Natural Earth draws who controls it);
- Northern Cyprus and Somaliland, without a code, go with Cyprus and Somalia. Antarctica is left out.
Points are projected (Equal Earth: areas can be compared), rounded to a grid, then thinned out border by border: a
border is cut at the points where three countries or more meet, so its two sides lose the same points.
"""

import json
import math
import sys

WIDTH = 8000.0
TOLERANCE = 2.4  # how far a thinned border may stray from the original, in units
MIN_AREA = 90.0  # islets smaller than this, in square units, are dropped unless they are all a country has
SMALL = 900.0  # a country smaller than this also gets a dot, to be seen and clicked
A = (1.340264, -0.081106, 0.000893, 0.003796)
ROOT3 = math.sqrt(3)
OVERSEAS = {"GF": (-55, -51, 2, 6), "GP": (-62, -60.9, 15.8, 16.6), "MQ": (-61.3, -60.7, 14.3, 15),
            "RE": (55, 56, -22, -20), "YT": (44, 46, -14, -12)}
SVALBARD = (10, 35, 74, 81)
CRIMEA = (32, 37, 44, 46.3)
MERGED = {"CYN": "CY", "SOL": "SO"}
# Codes of the events that have no outline of their own in the source: French and English names, then a position.
EXTRA = {
    "AQ": ("Antarctique", "Antarctica", None), "BV": ("Île Bouvet", "Bouvet Island", None),
    "CC": ("Îles Cocos", "Cocos (Keeling) Islands", (96.8, -12.2)), "CX": ("Île Christmas", "Christmas Island", (105.6, -10.5)),
    "GF": ("Guyane", "French Guiana", None), "GI": ("Gibraltar", "Gibraltar", (-5.35, 36.1)),
    "GP": ("Guadeloupe", "Guadeloupe", None), "MQ": ("Martinique", "Martinique", None),
    "RE": ("La Réunion", "Réunion", None), "SJ": ("Svalbard", "Svalbard", None),
    "TK": ("Tokelau", "Tokelau", (-171.8, -9.2)), "YT": ("Mayotte", "Mayotte", None),
}
# Shorter or clearer than the names of the source.
# West, east, south, north of the views offered on the page.
VIEWS = {
    "europe": (-13, 45, 34, 71), "middle_east": (24, 66, 11, 43), "africa": (-20, 53, -36, 38), "asia": (60, 148, -11, 55),
    "north_america": (-128, -58, 6, 60), "south_america": (-84, -33, -56, 14), "oceania": (110, 179, -48, 1),
}
RENAMED = {"CN": ("Chine", "China"), "US": ("États-Unis", "United States"), "SX": ("Sint Maarten", "Sint Maarten"),
           "PN": ("Îles Pitcairn", "Pitcairn Islands"), "BS": ("Bahamas", "Bahamas"), "GM": ("Gambie", "Gambia")}
SKIPPED = {"ATA", "KAS", "IOA", "ATC"}


def raw(lon, lat):
    t = math.asin(ROOT3 / 2 * math.sin(math.radians(lat)))
    t2 = t * t
    t6 = t2**3
    x = 2 * ROOT3 * math.radians(lon) * math.cos(t) / (3 * (9 * A[3] * t6 * t2 + 7 * A[2] * t6 + 3 * A[1] * t2 + A[0]))
    return x, t * (A[3] * t6 * t2 + A[2] * t6 + A[1] * t2 + A[0])


SCALE = WIDTH / (2 * raw(180, 0)[0])
TOP = raw(0, 84)[1]


def project(lon, lat):
    x, y = raw(lon, lat)
    return WIDTH / 2 + x * SCALE, (TOP - y) * SCALE


def inside(ring, box):
    lon = sum(p[0] for p in ring) / len(ring)
    lat = sum(p[1] for p in ring) / len(ring)
    return box[0] <= lon <= box[1] and box[2] <= lat <= box[3]


def owner(props, ring):
    a3 = props["ADM0_A3"]
    if a3 == "FRA":
        return next((k for k, box in OVERSEAS.items() if inside(ring, box)), "FR")
    if a3 == "NOR" and inside(ring, SVALBARD):
        return "SJ"
    if a3 == "RUS" and inside(ring, CRIMEA):
        return "UA"
    return MERGED.get(a3) or props["ISO_A2_EH"]


def area(points):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1], strict=True))) / 2


def snapped(points):
    """On the grid, without repeated points; the closing point is left out."""
    out = []
    for x, y in points:
        p = (round(x), round(y))
        if not out or p != out[-1]:
            out.append(p)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def junctions(rings):
    """Points where borders meet or part: they have more than two different neighbours."""
    near = {}
    for ring in rings:
        for i, p in enumerate(ring):
            near.setdefault(p, set()).update((ring[i - 1], ring[(i + 1) % len(ring)]))
    return {p for p, others in near.items() if len(others) > 2}


def thinned(line):
    """Douglas-Peucker, always run in the same direction so that both sides of a border get the same answer."""
    if line[0] > line[-1]:
        return thinned(line[::-1])[::-1]
    kept, todo = {0, len(line) - 1}, [(0, len(line) - 1)]
    while todo:
        i, j = todo.pop()
        (ax, ay), (bx, by) = line[i], line[j]
        length = math.hypot(bx - ax, by - ay)
        far, at = 0.0, None
        for k in range(i + 1, j):
            x, y = line[k]
            d = abs((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / length if length else math.hypot(x - ax, y - ay)
            if d > far:
                far, at = d, k
        if at is not None and far > TOLERANCE:
            kept.add(at)
            todo += [(i, at), (at, j)]
    return [line[k] for k in sorted(kept)]


def simplify(ring, corners):
    if len(ring) < 3:
        return ring
    cuts = [i for i, p in enumerate(ring) if p in corners]
    if len(cuts) < 2:  # an island, or a country inside another: cut at two points both sides agree on
        cuts = sorted({ring.index(min(ring)), ring.index(max(ring))})
    ring = ring[cuts[0]:] + ring[:cuts[0]]
    cuts = [c - cuts[0] for c in cuts] + [len(ring)]
    out = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        out += thinned([*ring[a:b], ring[b % len(ring)]])[:-1]
    return out


def path(points):
    """Relative and in whole units: the shortest form."""
    x, y = points[0]
    steps = []
    for a, b in points[1:]:
        steps += [a - x, b - y]
        x, y = a, b
    return f"M{points[0][0]} {points[0][1]}l" + " ".join(map(str, steps)).replace(" -", "-") + "z"


def view(west, east, south, north):
    lats = [south + (north - south) * i / 20 for i in range(21)]
    points = [project(lon, lat) for lon in (west, east) for lat in lats]
    xs, ys = zip(*points, strict=True)
    return [round(min(xs)), round(min(ys)), round(max(xs) - min(xs)), round(max(ys) - min(ys))]


def main(source, target):
    with open(source, encoding="utf-8") as f:
        features = json.load(f)["features"]
    parts, names, labels = {}, {}, {}
    for feature in features:
        props, geometry = feature["properties"], feature["geometry"]
        if props["ADM0_A3"] in SKIPPED:
            continue
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for rings in polygons:
            code = owner(props, rings[0])
            assert len(code) == 2, props["NAME"]
            parts.setdefault(code, []).append([[project(*p[:2]) for p in ring] for ring in rings])
        if props["ADM0_A3"] not in MERGED:
            code = props["ISO_A2_EH"]
            names[code] = RENAMED.get(code) or [n[0].upper() + n[1:] for n in (props["NAME_FR"], props["NAME_EN"])]
            labels[code] = project(props["LABEL_X"], props["LABEL_Y"])
    rings_of = {code: [[snapped(r) for r in p] for p in polygons] for code, polygons in parts.items()}
    corners = junctions([r for polygons in rings_of.values() for p in polygons for r in p])
    out = {}
    for code, polygons in sorted(parts.items()):
        total = sum(area(p[0]) for p in polygons)
        biggest = max(polygons, key=lambda p: area(p[0]))
        d = ""
        for rings, on_grid in zip(polygons, rings_of[code], strict=True):
            if area(rings[0]) < MIN_AREA:
                continue
            for ring in on_grid:
                points = simplify(ring, corners)
                if len(points) > 2:
                    d += path(points)
        center = labels.get(code)
        if center is None or total < SMALL:
            xs, ys = zip(*biggest[0], strict=True)
            center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        out[code] = {"d": d, "x": round(center[0]), "y": round(center[1]), "dot": total < SMALL}
        if code in names:
            out[code]["fr"], out[code]["en"] = names[code]
    for code, (french, english, position) in EXTRA.items():
        if code not in out:
            x, y = project(*position) if position else (None, None)
            out[code] = {"d": "", "x": x and round(x), "y": y and round(y), "dot": position is not None}
        out[code]["fr"], out[code]["en"] = french, english
    height = round(project(0, -57)[1])
    with open(target, "w", encoding="utf-8") as f:
        views = {"world": [0, 0, int(WIDTH), height]} | {name: view(*box) for name, box in VIEWS.items()}
        json.dump({"views": views, "countries": out}, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
