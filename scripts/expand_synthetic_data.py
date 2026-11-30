"""Expand the synthetic Household Organic dataset with non-grocery interests.

Adds 6 personas (gaming, home decor / LED, fashion, phone accessories,
smartwatch, audio / IEM) to the catalog, creates new users for them, and gives
a share of existing users one new persona concentrated in their most recent
days (an interest shift). Searches and engagements follow the same patterns as
the original data (session sizes, click rate, funnel ratios, hour-of-day mix,
max 30 searches per user).

Always reads the untouched originals from artifacts/data/backup/ and
overwrites artifacts/data/*.pkl, so re-running gives the same result.

Requires pandas >= 3 (the original pickles were written with pandas 3).
Usage: python scripts/expand_synthetic_data.py
"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "artifacts" / "data"
BACKUP_DIR = DATA_DIR / "backup"
SUFFIX = "household_organic"

REFERENCE_NOW = pd.Timestamp("2026-11-30 16:00:00")
WINDOW_START = pd.Timestamp("2026-10-31 00:00:00")
MAX_SEARCHES_PER_USER = 30

N_NEW_USERS = 200
EXISTING_USER_SHARE = 0.30  # share of existing users who pick up one new persona
RECENT_DAYS = 10  # new interest for existing users happens within the last N days

# Funnel stage of each engagement row (original data: PDP 77%, ATC 13%, Purchase 10%).
STAGE_PROBS = {"PDP": 0.77, "ATC": 0.13, "Purchase": 0.10}
SEARCH_CLICK_RATE = 0.61

rng = np.random.default_rng(SEED)
uuid_rng = np.random.default_rng(SEED + 1)


def new_uuid() -> str:
    return str(uuid.UUID(bytes=uuid_rng.bytes(16), version=4))


# ---------------------------------------------------------------------------
# Persona definitions
# ---------------------------------------------------------------------------
# keyword -> (c3_name, (min_price, max_price), [variants], [search modifiers])
PERSONAS: dict[str, dict] = {
    "gamer": {
        "c1": "Gaming",
        "c2": "Aksesoris & Konsol Gaming",
        "segment": "Gadget & Gaming",
        "brands": ["Logitech", "Razer", "Rexus", "Fantech", "SteelSeries", "Sony", "Nintendo"],
        "keywords": {
            "mouse gaming": ("Mouse Gaming", (85_000, 1_450_000), ["Wireless", "RGB", "Ultralight"], ["wireless", "rgb", "murah", "ringan"]),
            "keyboard mechanical": ("Keyboard Gaming", (250_000, 2_200_000), ["TKL", "Full Size", "60%"], ["tkl", "red switch", "hot swap", "rgb"]),
            "mousepad xl": ("Mousepad", (45_000, 450_000), ["XL 900x400", "Deskmat", "RGB"], ["deskmat", "besar", "rgb", "anime"]),
            "stik ps5": ("Controller", (750_000, 1_350_000), ["DualSense", "Edge", "Midnight Black"], ["dualsense", "original", "wireless", "putih"]),
            "controller pc": ("Controller", (180_000, 950_000), ["Wireless", "Wired", "Pro"], ["wireless", "bluetooth", "xbox", "android"]),
            "kursi gaming": ("Kursi Gaming", (1_200_000, 4_500_000), ["Ergonomic", "Recliner", "Fabric"], ["ergonomis", "murah", "footrest", "kain"]),
            "game nintendo switch": ("Game Konsol", (450_000, 850_000), ["Mario Kart 8", "Zelda TOTK", "Pokemon"], ["mario", "zelda", "pokemon", "original"]),
            "headset gaming": ("Headset Gaming", (199_000, 2_500_000), ["7.1 Surround", "Wireless", "Pro"], ["7.1", "wireless", "rgb", "mic"]),
        },
    },
    "home_decor": {
        "c1": "Rumah Tangga",
        "c2": "Dekorasi Rumah",
        "segment": "Home Decor",
        "brands": ["Yeelight", "Philips", "Xiaomi", "Informa", "Krisbow", "Kris", "Lumina Home"],
        "keywords": {
            "lampu led strip rgb": ("Lampu LED Strip", (49_000, 650_000), ["5 Meter", "10 Meter", "Smart WiFi"], ["5 meter", "wifi", "remote", "aesthetic"]),
            "lampu tidur aesthetic": ("Lampu Tidur", (35_000, 380_000), ["Moon Lamp", "Sunset Lamp", "Night Light"], ["sunset", "bulan", "kamar", "aesthetic"]),
            "lampu tumblr": ("Lampu Hias", (19_000, 150_000), ["10 Meter", "Tirai", "Warm White"], ["kamar", "tirai", "warm white", "baterai"]),
            "lampu meja led": ("Lampu Meja", (89_000, 699_000), ["Lipat", "Smart", "USB"], ["belajar", "lipat", "usb", "minimalis"]),
            "neon sign": ("Neon Sign", (120_000, 900_000), ["Custom", "Good Vibes", "Aesthetic"], ["custom", "kamar", "kafe", "aesthetic"]),
            "jam dinding minimalis": ("Jam Dinding", (59_000, 450_000), ["Kayu", "Silent", "Besar"], ["kayu", "silent", "besar", "estetik"]),
            "tanaman artificial": ("Tanaman Hias", (29_000, 350_000), ["Monstera", "Kaktus", "Pot Set"], ["monstera", "kaktus", "pot", "meja"]),
            "cermin dinding": ("Cermin Dekorasi", (99_000, 1_250_000), ["Bulat", "Arch", "Full Body"], ["bulat", "aesthetic", "besar", "kamar"]),
        },
    },
    "fashion_lover": {
        "c1": "Fashion",
        "c2": "Pakaian, Sepatu & Aksesoris",
        "segment": "Fashion & Lifestyle",
        "brands": ["Erigo", "Uniqlo", "3Second", "Compass", "Ventela", "Adidas", "Nike", "Eiger"],
        "keywords": {
            "kaos oversize": ("Kaos", (59_000, 249_000), ["Hitam", "Putih", "Graphic"], ["pria", "wanita", "hitam", "katun"]),
            "kemeja linen": ("Kemeja", (149_000, 499_000), ["Lengan Panjang", "Lengan Pendek", "Krem"], ["pria", "wanita", "putih", "slim fit"]),
            "celana cargo": ("Celana", (149_000, 549_000), ["Baggy", "Slim", "Khaki"], ["pria", "baggy", "hitam", "parasut"]),
            "hoodie": ("Jaket & Hoodie", (159_000, 699_000), ["Oversize", "Zipper", "Fleece"], ["oversize", "polos", "zipper", "pria"]),
            "dress wanita": ("Dress", (129_000, 599_000), ["Midi", "Floral", "Linen"], ["midi", "floral", "kondangan", "casual"]),
            "sneakers putih": ("Sepatu Sneakers", (249_000, 1_899_000), ["Low", "High", "Canvas"], ["pria", "wanita", "canvas", "original"]),
            "sepatu lari": ("Sepatu Olahraga", (399_000, 2_499_000), ["Road", "Trail", "Daily Trainer"], ["pria", "wanita", "ringan", "original"]),
            "tas selempang": ("Tas", (89_000, 699_000), ["Sling Bag", "Waist Bag", "Tote"], ["pria", "wanita", "anti air", "kecil"]),
        },
    },
    "phone_accessories": {
        "c1": "Handphone & Tablet",
        "c2": "Aksesoris Handphone",
        "segment": "Gadget & Gaming",
        "brands": ["Spigen", "Baseus", "Anker", "Ugreen", "Ringke", "Vivan", "Robot"],
        "keywords": {
            "case iphone 15": ("Casing Handphone", (49_000, 499_000), ["Clear", "MagSafe", "Armor"], ["magsafe", "bening", "anti crack", "pro max"]),
            "casing samsung a55": ("Casing Handphone", (35_000, 299_000), ["Clear", "Soft Case", "Armor"], ["bening", "softcase", "anti crack", "lucu"]),
            "tempered glass": ("Pelindung Layar", (25_000, 199_000), ["Full Cover", "Privacy", "Anti Glare"], ["full", "privacy", "iphone", "samsung"]),
            "charger fast charging": ("Charger", (89_000, 699_000), ["20W", "65W GaN", "33W"], ["20w", "65w", "type c", "original"]),
            "kabel type c": ("Kabel Data", (29_000, 249_000), ["1 Meter", "2 Meter", "Braided"], ["1 meter", "2 meter", "fast charging", "lightning"]),
            "powerbank": ("Powerbank", (149_000, 899_000), ["10000mAh", "20000mAh", "MagSafe"], ["10000mah", "20000mah", "magsafe", "fast charging"]),
            "phone holder mobil": ("Holder Handphone", (49_000, 399_000), ["Magnetic", "Dashboard", "AC Vent"], ["magnetic", "dashboard", "motor", "magsafe"]),
        },
    },
    "wearable": {
        "c1": "Handphone & Tablet",
        "c2": "Wearable",
        "segment": "Gadget & Gaming",
        "brands": ["Xiaomi", "Samsung", "Huawei", "Amazfit", "Garmin", "Apple"],
        "keywords": {
            "smartwatch": ("Smartwatch", (499_000, 7_999_000), ["Active", "Pro", "GPS"], ["amoled", "gps", "pria", "wanita"]),
            "smart band": ("Smart Band", (299_000, 899_000), ["9", "Fit", "Active"], ["murah", "amoled", "sport", "nfc"]),
            "smartwatch anak": ("Smartwatch Anak", (249_000, 999_000), ["GPS Tracker", "4G", "Video Call"], ["gps", "4g", "video call", "murah"]),
            "strap smartwatch": ("Strap Smartwatch", (29_000, 249_000), ["Silicone", "Milanese", "Leather"], ["22mm", "silicone", "milanese", "kulit"]),
            "smartwatch garmin": ("Smartwatch", (2_499_000, 9_999_000), ["Forerunner", "Venu", "Instinct"], ["forerunner", "lari", "gps", "original"]),
        },
    },
    "audio_lover": {
        "c1": "Audio",
        "c2": "Earphone & Headphone",
        "segment": "Gadget & Gaming",
        "brands": ["Sony", "JBL", "Soundcore", "KZ", "Moondrop", "Truthear", "Simgot", "Edifier", "Sennheiser"],
        "keywords": {
            "tws": ("Earphone TWS", (199_000, 3_999_000), ["ANC", "Pro", "Sport"], ["anc", "noise cancelling", "murah", "bass"]),
            "headset bluetooth": ("Headphone", (299_000, 5_499_000), ["ANC", "Over Ear", "On Ear"], ["anc", "over ear", "bass", "wireless"]),
            "earphone kabel": ("Earphone", (49_000, 450_000), ["Jack 3.5mm", "Type C", "Mic"], ["type c", "3.5mm", "mic", "bass"]),
            "iem": ("IEM", (199_000, 3_500_000), ["Hybrid", "Dynamic Driver", "Planar"], ["hybrid", "single dd", "planar", "budget"]),
            "iem kz": ("IEM", (199_000, 899_000), ["ZSN Pro X", "ZS10 Pro", "EDX Pro"], ["zsn pro", "zs10", "edx", "mic"]),
            "eartips iem": ("Aksesoris Audio", (39_000, 199_000), ["Silicone", "Foam", "Wide Bore"], ["foam", "silicone", "spinfit", "wide bore"]),
            "dac dongle": ("DAC & Amplifier", (199_000, 2_499_000), ["Type C", "Balanced 4.4", "3.5mm"], ["type c", "4.4mm", "hires", "android"]),
            "kabel iem": ("Aksesoris Audio", (59_000, 699_000), ["0.78mm 2pin", "MMCX", "4.4mm"], ["2pin", "mmcx", "4.4", "upgrade"]),
        },
    },
}

# Primary-persona brands in the original data: some new personas pair naturally.
PERSONA_PAIRS = {
    "gamer": ["audio_lover", "home_decor", "phone_accessories"],
    "home_decor": ["fashion_lover", "gamer"],
    "fashion_lover": ["wearable", "phone_accessories", "home_decor"],
    "phone_accessories": ["audio_lover", "wearable"],
    "wearable": ["audio_lover", "fashion_lover", "phone_accessories"],
    "audio_lover": ["gamer", "phone_accessories", "wearable"],
}

NEW_MERCHANTS = [
    ("GMR-61011", "Gamer Zone ID"),
    ("GAD-61022", "Gadget Corner"),
    ("AUD-61033", "Audiophile Store"),
    ("FSH-61044", "Urban Style Official"),
    ("DEK-61055", "Rumah Estetik"),
    ("BLI-60001", "Blibli Official Store"),
]
PERSONA_MERCHANTS = {
    "gamer": ["GMR-61011", "GAD-61022", "BLI-60001"],
    "home_decor": ["DEK-61055", "BLI-60001"],
    "fashion_lover": ["FSH-61044", "BLI-60001"],
    "phone_accessories": ["GAD-61022", "BLI-60001"],
    "wearable": ["GAD-61022", "BLI-60001"],
    "audio_lover": ["AUD-61033", "GAD-61022", "BLI-60001"],
}
MERCHANT_NAME = dict(NEW_MERCHANTS)

# Which brands actually sell each keyword's product (keeps names like
# "Nintendo Mousepad" out of the catalog).
_GAMING_PERIPH = ["Logitech", "Razer", "Rexus", "Fantech", "SteelSeries"]
_PHONE_PROTECT = ["Spigen", "Ringke", "Baseus"]
_PHONE_POWER = ["Anker", "Baseus", "Ugreen", "Vivan", "Robot"]
_LAMP = ["Yeelight", "Philips", "Xiaomi", "Krisbow", "Lumina Home"]
_DECOR = ["Informa", "Kris", "Lumina Home"]
_CASUAL = ["Erigo", "Uniqlo", "3Second"]
_HEADPHONE = ["Sony", "JBL", "Soundcore", "Edifier", "Sennheiser"]
_HIFI = ["KZ", "Moondrop", "Truthear", "Simgot"]
KEYWORD_BRANDS = {
    "mouse gaming": _GAMING_PERIPH, "keyboard mechanical": _GAMING_PERIPH, "mousepad xl": _GAMING_PERIPH,
    "headset gaming": _GAMING_PERIPH, "stik ps5": ["Sony"], "controller pc": ["Logitech", "Rexus", "Fantech", "8BitDo"],
    "kursi gaming": ["Rexus", "Fantech", "Razer", "Ergotec"], "game nintendo switch": ["Nintendo"],
    "lampu led strip rgb": _LAMP, "lampu tidur aesthetic": ["Yeelight", "Xiaomi", "Informa", "Lumina Home"],
    "lampu tumblr": ["Lumina Home", "Krisbow", "Kris"], "lampu meja led": _LAMP + ["Informa"],
    "neon sign": ["Lumina Home", "Informa"], "jam dinding minimalis": _DECOR, "tanaman artificial": _DECOR,
    "cermin dinding": _DECOR,
    "kaos oversize": _CASUAL, "kemeja linen": _CASUAL, "celana cargo": _CASUAL + ["Eiger"],
    "hoodie": _CASUAL + ["Adidas", "Nike"], "dress wanita": ["Uniqlo", "Cotton Ink", "3Second"],
    "sneakers putih": ["Compass", "Ventela", "Adidas", "Nike"], "sepatu lari": ["Adidas", "Nike", "Ortuseight"],
    "tas selempang": ["Eiger", "Erigo", "Adidas", "Nike"],
    "case iphone 15": _PHONE_PROTECT, "casing samsung a55": _PHONE_PROTECT,
    "tempered glass": _PHONE_PROTECT + ["Vivan"], "charger fast charging": _PHONE_POWER,
    "kabel type c": _PHONE_POWER, "powerbank": _PHONE_POWER, "phone holder mobil": ["Baseus", "Ugreen", "Spigen", "Robot"],
    "smartwatch": ["Xiaomi", "Samsung", "Huawei", "Amazfit", "Apple"], "smart band": ["Xiaomi", "Huawei", "Amazfit"],
    "smartwatch anak": ["Imoo", "Xiaomi"], "strap smartwatch": ["Apple", "Samsung", "Xiaomi", "Strapku"],
    "smartwatch garmin": ["Garmin"],
    "tws": _HEADPHONE, "headset bluetooth": _HEADPHONE, "earphone kabel": ["Sony", "JBL", "KZ", "Edifier"],
    "iem": _HIFI + ["Sennheiser"], "iem kz": ["KZ"], "eartips iem": ["SpinFit", "Moondrop", "Truthear", "KZ"],
    "dac dongle": ["Moondrop", "Simgot", "FiiO"], "kabel iem": _HIFI,
}
for _spec in PERSONAS.values():
    _spec["brands"] = sorted({b for kw in _spec["keywords"] for b in KEYWORD_BRANDS[kw]})

NAME_FIXES = {"Iem": "IEM", "Ps5": "PS5", "Xl": "XL", "Rgb": "RGB", "Led": "LED", "Pc": "PC", "Tws": "TWS",
              "Dac": "DAC", "Kz": "KZ", "A55": "A55", "Type C": "Type-C"}


def display_name(kw: str) -> str:
    name = kw.title()
    for a, b in NAME_FIXES.items():
        name = " ".join(b if w == a else w for w in name.split(" ")) if " " not in a else name.replace(a, b)
    return name

TYPO_MAP = {"wireless": "wirelles", "mechanical": "mekanikal", "aesthetic": "estetik", "smartwatch": "smart watch", "headset": "headseat", "casing": "case", "sneakers": "sneaker"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_originals() -> dict[str, pd.DataFrame]:
    # read_pickle can execute code from the file; these are the project's own
    # synthetic data files (from data.zip), so they are trusted here.
    names = ["catalog", "engagements", "searches", "user_profiles"]
    return {n: pd.read_pickle(BACKUP_DIR / f"{n}_{SUFFIX}.pkl") for n in names}


def round_price(x: float) -> float:
    step = 500 if x < 100_000 else 1_000
    return float(round(x / step) * step)


def build_catalog(catalog: pd.DataFrame) -> pd.DataFrame:
    next_no = int(catalog.product_sku.str[4:9].astype(int).max()) + 1
    rows = []
    for persona, spec in PERSONAS.items():
        for kw, (c3, (lo, hi), variants, _) in spec["keywords"].items():
            kw_brands = KEYWORD_BRANDS[kw]
            n_products = int(rng.integers(5, 8))
            # Every brand that sells this keyword gets at least one product; extra slots repeat brands.
            brands = list(rng.permutation(kw_brands)) + list(rng.choice(kw_brands, size=max(0, n_products - len(kw_brands))))
            for brand in brands:
                variant = variants[int(rng.integers(len(variants)))]
                merchant = rng.choice(PERSONA_MERCHANTS[persona])
                price = round_price(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                rows.append({
                    "product_sku": f"{merchant[:3]}-{next_no}-{next_no - 60000:05d}",
                    "product_gdn_name": f"{brand} {display_name(kw)} {variant}",
                    "c1_name": spec["c1"],
                    "c2_name": spec["c2"],
                    "c3_name": c3,
                    "offer_price": price,
                    "brand": str(brand),
                    "merchant_code": str(merchant),
                    "merchant_name": MERCHANT_NAME[merchant],
                    "base_keyword": kw,
                    "persona": persona,
                })
                next_no += 1
    new = pd.DataFrame(rows).astype(catalog.dtypes.to_dict())
    return pd.concat([catalog, new], ignore_index=True)


def make_weights(k: int) -> list[float]:
    w = np.sort(rng.dirichlet(np.ones(k) * 1.5))[::-1]
    w = np.round(w, 3)
    w[0] = round(1 - w[1:].sum(), 3)
    return [float(x) for x in w]


def build_new_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    start = int(profiles.user_id.str[3:].astype(int).max()) + 1
    persona_names = list(PERSONAS)
    activity_p = profiles.activity.value_counts(normalize=True)
    tier_p = profiles.price_tier.value_counts(normalize=True)
    rows = []
    for i in range(N_NEW_USERS):
        primary = persona_names[int(rng.integers(len(persona_names)))]
        k = int(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))
        others = list(rng.choice(PERSONA_PAIRS[primary], size=min(k - 1, len(PERSONA_PAIRS[primary])), replace=False))
        personas = [primary] + [str(p) for p in others]
        rows.append({
            "user_id": f"SYN{start + i:07d}",
            "personas": personas,
            "persona_weights": make_weights(len(personas)) if len(personas) > 1 else [1.0],
            "activity": str(rng.choice(activity_p.index, p=activity_p.values)),
            "segment": PERSONAS[primary]["segment"],
            "favorite_brands": {p: str(rng.choice(PERSONAS[p]["brands"])) for p in personas},
            "price_tier": str(rng.choice(tier_p.index, p=tier_p.values)),
        })
    return pd.DataFrame(rows).astype(profiles.dtypes.to_dict())


def search_keyword(base: str, persona: str, fav_brand: str) -> str:
    mods = PERSONAS[persona]["keywords"][base][3]
    r = rng.random()
    if r < 0.30:
        kw = base
    elif r < 0.65:
        kw = f"{base} {rng.choice(mods)}"
    elif r < 0.85 and fav_brand in KEYWORD_BRANDS[base]:
        kw = f"{base} {fav_brand.lower()}"
    elif r < 0.85:
        kw = f"{base} {rng.choice(mods)}"
    else:
        kw = f"{base} {rng.choice(mods)} {rng.choice(mods)}"
    if rng.random() < 0.06:
        for a, b in TYPO_MAP.items():
            if a in kw:
                kw = kw.replace(a, b, 1)
                break
    return kw


def random_times(n: int, start: pd.Timestamp, hour_p: np.ndarray) -> list[pd.Timestamp]:
    days = (REFERENCE_NOW.normalize() - start.normalize()).days
    out = []
    for _ in range(n):
        while True:
            day = start.normalize() + pd.Timedelta(days=int(rng.integers(0, days + 1)))
            ts = day + pd.Timedelta(hours=int(rng.choice(24, p=hour_p)), seconds=int(rng.integers(0, 3600)))
            if start <= ts <= REFERENCE_NOW - pd.Timedelta(minutes=30):
                out.append(ts)
                break
    return out


def pick_products(cands: pd.DataFrame, fav_brand: str, tier: str, n: int) -> pd.DataFrame:
    w = np.ones(len(cands))
    w[cands.brand.to_numpy() == fav_brand] *= 4
    rank = cands.offer_price.rank(pct=True).to_numpy()
    if tier == "hemat":
        w *= 1.6 - rank
    elif tier == "premium":
        w *= 0.4 + rank
    idx = rng.choice(len(cands), size=min(n, len(cands)), replace=False, p=w / w.sum())
    return cands.iloc[idx]


def generate_activity(user: dict, personas: list[str], weights: list[float], n_searches: int,
                      start: pd.Timestamp, catalog: pd.DataFrame, hour_p: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Generate sessions of searches plus their PDP/ATC/Purchase rows for one user."""
    searches, engs = [], []
    session_starts = sorted(random_times(max(1, int(np.ceil(n_searches / 2.5))), start, hour_p))
    remaining = n_searches
    for s_start in session_starts:
        if remaining <= 0:
            break
        size = min(remaining, int(rng.integers(1, 7)) if len(session_starts) > 1 else remaining)
        remaining -= size
        session_id = new_uuid()
        t = s_start
        for _ in range(size):
            persona = str(rng.choice(personas, p=np.array(weights) / sum(weights)))
            base = str(rng.choice(list(PERSONAS[persona]["keywords"])))
            fav = user["favorite_brands"].get(persona, "")
            search_id = new_uuid()
            searches.append({
                "user_id": user["user_id"], "datetime": t,
                "days_ago": (REFERENCE_NOW.normalize() - t.normalize()).days,
                "search_internal_keyword": search_keyword(base, persona, fav),
                "search_id": search_id, "session_id": session_id,
            })
            if rng.random() < SEARCH_CLICK_RATE:
                n_click = int(rng.choice([1, 2, 3], p=[0.6, 0.27, 0.13]))
                cands = catalog[catalog.base_keyword == base]
                ct = t
                for _, p in pick_products(cands, fav, user["price_tier"], n_click).iterrows():
                    ct = ct + pd.Timedelta(seconds=int(rng.integers(8, 160)))
                    stage = str(rng.choice(list(STAGE_PROBS), p=list(STAGE_PROBS.values())))
                    et = ct + (pd.Timedelta(seconds=int(rng.integers(20, 600))) if stage != "PDP" else pd.Timedelta(0))
                    engs.append({
                        "datetime": min(et, REFERENCE_NOW), "user_id": user["user_id"], "search_id": search_id,
                        "session_id": session_id, "product_sku": p.product_sku, "product_name": p.product_gdn_name,
                        "c1_name": p.c1_name, "c2_name": p.c2_name, "c3_name": p.c3_name, "price": p.offer_price,
                        "brand": p.brand, "merchant_code": p.merchant_code, "merchant_name": p.merchant_name,
                        "engagement_type": stage,
                    })
                t = ct
            t = t + pd.Timedelta(seconds=int(rng.integers(30, 300)))
    return searches, engs


def n_searches_for(activity: str) -> int:
    if activity == "heavy":
        return int(rng.integers(24, 31))
    if activity == "regular":
        return int(rng.integers(6, 23))
    return int(rng.integers(1, 10))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    orig = load_originals()
    catalog, eng, srch, prof = orig["catalog"], orig["engagements"], orig["searches"], orig["user_profiles"]
    hour_p = srch.datetime.dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0).to_numpy()
    hour_p = hour_p / hour_p.sum()

    catalog = build_catalog(catalog)

    # New users
    new_prof = build_new_profiles(prof)
    new_s, new_e = [], []
    for user in new_prof.to_dict("records"):
        s, e = generate_activity(user, user["personas"], user["persona_weights"], n_searches_for(user["activity"]),
                                 WINDOW_START, catalog, hour_p)
        new_s += s
        new_e += e

    # Existing users: add one new persona, active only in the last RECENT_DAYS days
    prof = prof.copy()
    picked = prof.sample(frac=EXISTING_USER_SHARE, random_state=SEED).index
    recent_start = REFERENCE_NOW.normalize() - pd.Timedelta(days=RECENT_DAYS)
    for idx in picked:
        user = prof.loc[idx].to_dict()
        persona = str(rng.choice(list(PERSONAS)))
        new_w = round(float(rng.uniform(0.2, 0.4)), 3)
        weights = [round(w * (1 - new_w), 3) for w in user["persona_weights"]] + [new_w]
        weights[0] = round(1 - sum(weights[1:]), 3)
        fav = dict(user["favorite_brands"])
        fav[persona] = str(rng.choice(PERSONAS[persona]["brands"]))
        prof.at[idx, "personas"] = list(user["personas"]) + [persona]
        prof.at[idx, "persona_weights"] = weights
        prof.at[idx, "favorite_brands"] = fav
        user["favorite_brands"] = fav
        n_new = {"heavy": (6, 12), "regular": (3, 8), "light": (1, 4)}[user["activity"]]
        s, e = generate_activity(user, [persona], [1.0], int(rng.integers(*n_new)), recent_start, catalog, hour_p)
        new_s += s
        new_e += e

    srch_all = pd.concat([srch, pd.DataFrame(new_s).astype(srch.dtypes.to_dict())], ignore_index=True)
    eng_all = pd.concat([eng, pd.DataFrame(new_e).astype(eng.dtypes.to_dict())], ignore_index=True)

    # Keep the 30-most-recent-searches cap; drop engagements of searches that fall off
    srch_all = (srch_all.sort_values(["user_id", "datetime"], ascending=[True, False])
                .groupby("user_id", sort=False).head(MAX_SEARCHES_PER_USER).reset_index(drop=True))
    eng_all = eng_all[eng_all.search_id.isin(srch_all.search_id)]
    eng_all = eng_all.sort_values(["user_id", "datetime"]).reset_index(drop=True)

    prof_all = pd.concat([prof, new_prof], ignore_index=True)

    out = {"catalog": catalog, "engagements": eng_all, "searches": srch_all, "user_profiles": prof_all}
    for name, df in out.items():
        df.to_pickle(DATA_DIR / f"{name}_{SUFFIX}.pkl")
        print(f"{name:14s} {len(orig[name]):>6} -> {len(df):>6} rows")


if __name__ == "__main__":
    main()
