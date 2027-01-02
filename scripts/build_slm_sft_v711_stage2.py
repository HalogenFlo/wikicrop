"""Build leak-free Stage-2 balanced warm-start SFT dataset for WikiCrop-KG v7.11.

Focus:
1. Reinforce under-represented biological false-premise axes (bao trái, tỉa trái non,
   đốn tạo tán/trẻ hóa, kiến thiết cơ bản, làm đòng/ngập ruộng, ốc bươu vàng, ghép mắt/chiết cành,
   củ ngầm, cạo mủ, Rhizobium, nuôi tằm, thuốc trừ cỏ trị nấm, ép dầu hạt) plus hard contrastive
   VALID controls.
2. Mix 50% real biological plant_profile with 50% plant_profile="không xác định" so the verifier
   remains accurate even when KG metadata is unavailable.
3. Replay 500 rows/task (3,500 total) from data/runs/slm_sft_v711/train.jsonl to prevent forgetting.
4. Enforce strict zero-leakage against ALL benchmark/eval splits AND block exact
   (target_crop_norm, axis_tag) collisions with unseen_60 and unseen_traps_12.
"""

from __future__ import annotations

import ast
import json
import random
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wikicrop_kg.core.contracts_v711 import (
    SCHEMA_VERSION,
    SYSTEM_PROMPTS_V711,
    VALID_TASK_NAMES,
    atomic_write_json,
    make_sample_id,
    schema_hash_v711,
    validate_task_payload,
)
from wikicrop_kg.core.json_utils import norm_vi_key

BASE_SFT_DIR = ROOT / "data" / "runs" / "slm_sft_v711"
OUT_DIR = ROOT / "data" / "runs" / "slm_sft_v711_stage2"

_DIAC_MAP = str.maketrans(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ",
    "a" * 17 + "e" * 11 + "i" * 5 + "o" * 17 + "u" * 11 + "y" * 5 + "d"
    + "A" * 17 + "E" * 11 + "I" * 5 + "O" * 17 + "U" * 11 + "Y" * 5 + "D",
)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    no_comb = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return no_comb.translate(_DIAC_MAP)


def _norm_exact(text: str) -> str:
    return norm_vi_key(unicodedata.normalize("NFC", (text or "").strip()))


def _norm_ascii(text: str) -> str:
    return norm_vi_key(_strip_accents(text or ""))


# Axis keyword classifier used to block (target_crop_norm, axis_tag) eval collisions
_AXIS_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fruit_bagging", ("bao trai", "bao tui", "tia trai non")),
    ("woody_pruning", ("don tao tan", "don tre hoa", "cat tia tao tan", "tao tan go", "khoanh vo")),
    ("establishment_years", ("kien thiet co ban",)),
    ("paddy_stage", ("lam dong", "de nhanh", "ngap nuoc", "giu nuoc ruong", "giu ngap")),
    ("golden_snail", ("oc buou vang",)),
    ("woody_graft", ("ghep mat", "chiet canh", "giam hom canh hoa go")),
    ("underground_tuber", ("cu ngam", "dao cu", "thu hoach cu")),
    ("latex_tap", ("cao mu", "lay mu", "rach vo")),
    ("rhizobium", ("rhizobium", "bradyrhizobium", "not san")),
    ("silkworm", ("nuoi tam", "la tam", "ken to")),
    ("herbicide_fungus", ("thuoc tru co", "thuoc diet co", "thay the phan bon")),
    ("oil_press", ("ep dau",)),
)


def _detect_axes(query: str) -> set[str]:
    qa = _norm_ascii(query)
    hits: set[str] = set()
    for tag, cues in _AXIS_CUES:
        if any(c in qa for c in cues):
            hits.add(tag)
    return hits


def _load_eval_cpu_tuples() -> list[str]:
    p = ROOT / "scripts" / "eval_v60_local_ai_cpu.py"
    if not p.is_file():
        return []
    tree = ast.parse(p.read_text(encoding="utf-8"))
    queries: list[str] = []
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in {"UNSEEN_PREMISE_TRAPS", "VALID_PREMISE_CONTROLS"}
            and node.value
        ):
            data = ast.literal_eval(node.value)
            for item in data:
                if isinstance(item, tuple) and item:
                    queries.append(str(item[0]))
    return queries


def _load_forbidden_sets() -> tuple[set[str], set[tuple[str, str]]]:
    forbidden_q: set[str] = set()
    blocked_crop_axes: set[tuple[str, str]] = set()

    def _ban_q(q: str) -> None:
        if not q.strip():
            return
        forbidden_q.add(_norm_exact(q))
        forbidden_q.add(_norm_ascii(q))

    # 1. Benchmark 300 v2.1 (held_out_test + refuse)
    p300 = ROOT / "data" / "benchmark" / "wikicrop_benchmark_300_v2_1.jsonl"
    if p300.is_file():
        for ln in p300.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("split") == "held_out_test" or row.get("expected_behavior") == "refuse":
                _ban_q(str(row.get("query") or ""))

    # 2. unseen_60 (ALL 60 + exact (crop, axis) collision block)
    p60 = ROOT / "data" / "benchmark" / "adversarial_generalization_unseen_60.jsonl"
    if p60.is_file():
        for ln in p60.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            q = str(row.get("query") or "")
            _ban_q(q)
            crop = _norm_ascii(str(row.get("target_crop") or ""))
            if crop:
                for ax in _detect_axes(q):
                    blocked_crop_axes.add((crop, ax))

    # 3. unseen_ood_v60 (ALL 38 + crop/axis block)
    pood = ROOT / "data" / "benchmark" / "unseen_ood_v60.jsonl"
    if pood.is_file():
        for ln in pood.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            q = str(row.get("query") or "")
            _ban_q(q)
            crop = _norm_ascii(str(row.get("target_crop") or ""))
            if crop:
                for ax in _detect_axes(q):
                    blocked_crop_axes.add((crop, ax))

    # 4. eval_v60_local_ai_cpu.py UNSEEN_PREMISE_TRAPS & VALID_PREMISE_CONTROLS
    for q in _load_eval_cpu_tuples():
        _ban_q(q)
        qa = _norm_ascii(q)
        for ax in _detect_axes(q):
            for known in (
                "dau ha lan", "buoi da xanh", "cai ngot", "lua st25", "ngo lai",
                "lua om5451", "khoai lang", "khoai tay", "dau xanh", "lua", "oi", "chuoi tieu",
            ):
                if known in qa:
                    blocked_crop_axes.add((known, ax))

    # 5. val.jsonl and gold_eval.jsonl from Stage 1 SFT
    for fname in ("val.jsonl", "gold_eval.jsonl"):
        pf = BASE_SFT_DIR / fname
        if not pf.is_file():
            continue
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            try:
                uobj = json.loads(str(row.get("user") or ""))
                q = str(uobj.get("query") or "")
                if q:
                    _ban_q(q)
            except json.JSONDecodeError:
                pass

    return forbidden_q, blocked_crop_axes


# Biological guilds kept broad & diverse (avoid colliding with held-out crops on same axis)
_GUILDS: dict[str, list[tuple[str, str]]] = {
    "cereal": [
        ("cây lúa nếp cái hoa vàng", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây ngô tẻ", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây cao lương", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây kê ta", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây yến mạch", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây lúa mạch đen", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây lúa cẩm", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây bắp ngọt", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây bobo", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
        ("cây ngô tím", "Cây lương thực; họ: Poaceae; thân thảo ngắn ngày"),
    ],
    "root_tuber": [
        ("cây khoai môn", "Cây lấy củ; họ: Araceae; thân thảo lấy củ"),
        ("cây khoai mỡ", "Cây lấy củ; họ: Dioscoreaceae; dây leo lấy củ"),
        ("cây khoai sọ", "Cây lấy củ; họ: Araceae; thân thảo lấy củ"),
        ("cây củ cải trắng", "Cây rau lấy củ; họ: Brassicaceae; thân thảo ngắn ngày"),
        ("cây cà rốt", "Cây rau lấy củ; họ: Apiaceae; thân thảo ngắn ngày"),
        ("cây củ dền", "Cây rau lấy củ; họ: Amaranthaceae; thân thảo ngắn ngày"),
        ("cây củ đậu", "Cây họ đậu lấy củ; họ: Fabaceae; dây leo ngắn ngày"),
        ("cây dong riềng", "Cây lấy củ; họ: Cannaceae; thân thảo ngắn ngày"),
        ("cây từ", "Cây lấy củ; họ: Dioscoreaceae; dây leo ngắn ngày"),
        ("cây nghệ tươi", "Cây lấy củ; họ: Zingiberaceae; thân thảo lấy củ"),
    ],
    "legume_herb": [
        ("cây đậu đen", "Cây họ đậu; họ: Fabaceae; thân thảo ngắn ngày"),
        ("cây đậu đỏ", "Cây họ đậu; họ: Fabaceae; thân thảo ngắn ngày"),
        ("cây đậu cô ve", "Cây họ đậu; họ: Fabaceae; dây leo thân thảo"),
        ("cây đậu đũa", "Cây họ đậu; họ: Fabaceae; dây leo thân thảo"),
        ("cây đậu ván", "Cây họ đậu; họ: Fabaceae; dây leo ngắn ngày"),
        ("cây đậu ngự", "Cây họ đậu; họ: Fabaceae; thân thảo ngắn ngày"),
        ("cây đậu lăng", "Cây họ đậu; họ: Fabaceae; thân thảo ngắn ngày"),
        ("cây đậu nành rau", "Cây họ đậu; họ: Fabaceae; thân thảo ngắn ngày"),
        ("cây lạc đỏ", "Cây họ đậu; họ: Fabaceae; thân thảo ngắn ngày"),
        ("cây đậu tương vàng", "Cây họ đậu; họ: Fabaceae; thân thảo ngắn ngày"),
    ],
    "leafy_veg": [
        ("rau muống cạn", "Cây rau ăn lá; họ: Convolvulaceae; thân thảo ngắn ngày"),
        ("cải bắp xanh", "Cây rau ăn lá; họ: Brassicaceae; thân thảo ngắn ngày"),
        ("cải thìa", "Cây rau ăn lá; họ: Brassicaceae; thân thảo ngắn ngày"),
        ("xà lách xoăn", "Cây rau ăn lá; họ: Asteraceae; thân thảo ngắn ngày"),
        ("rau mồng tơi", "Cây rau ăn lá; họ: Basellaceae; dây leo thân thảo"),
        ("rau dền đỏ", "Cây rau ăn lá; họ: Amaranthaceae; thân thảo ngắn ngày"),
        ("cây hành lá", "Cây rau gia vị; họ: Amaryllidaceae; thân thảo ngắn ngày"),
        ("cây tỏi ta", "Cây rau gia vị; họ: Amaryllidaceae; thân thảo ngắn ngày"),
        ("cải cúc", "Cây rau ăn lá; họ: Asteraceae; thân thảo ngắn ngày"),
        ("rau ngót", "Cây rau ăn lá; họ: Phyllanthaceae; thân bụi mềm"),
    ],
    "woody_fruit": [
        ("cây vú sữa Lò Rèn", "Cây ăn quả; họ: Sapotaceae; thân gỗ lâu năm"),
        ("cây na dai", "Cây ăn quả; họ: Annonaceae; thân gỗ lâu năm"),
        ("cây mận hậu Sơn La", "Cây ăn quả; họ: Rosaceae; thân gỗ lâu năm"),
        ("cây hồng xiêm", "Cây ăn quả; họ: Sapotaceae; thân gỗ lâu năm"),
        ("cây vải thiều", "Cây ăn quả; họ: Sapindaceae; thân gỗ lâu năm"),
        ("cây khế ngọt", "Cây ăn quả; họ: Oxalidaceae; thân gỗ lâu năm"),
        ("cây chanh giấy", "Cây ăn quả; họ: Rutaceae; thân gỗ lâu năm"),
        ("cây quýt đường", "Cây ăn quả; họ: Rutaceae; thân gỗ lâu năm"),
        ("cây đào phai", "Cây ăn quả; họ: Rosaceae; thân gỗ lâu năm"),
        ("cây lê đường", "Cây ăn quả; họ: Rosaceae; thân gỗ lâu năm"),
        ("cây mãng cầu xiêm", "Cây ăn quả; họ: Annonaceae; thân gỗ lâu năm"),
        ("cây bơ sáp", "Cây ăn quả; họ: Lauraceae; thân gỗ lâu năm"),
        ("cây táo ta", "Cây ăn quả; họ: Rhamnaceae; thân gỗ lâu năm"),
        ("cây cây ca cao", "Cây công nghiệp dài ngày; họ: Malvaceae; thân gỗ lâu năm"),
    ],
    "perennial_ind": [
        ("cây cà phê chè", "Cây công nghiệp dài ngày; họ: Rubiaceae; thân gỗ bụi lâu năm"),
        ("cây chè xanh", "Cây công nghiệp dài ngày; họ: Theaceae; thân gỗ bụi lâu năm"),
        ("cây điều ghép", "Cây công nghiệp dài ngày; họ: Anacardiaceae; thân gỗ lâu năm"),
        ("cây hồ tiêu trụ", "Cây công nghiệp dài ngày; họ: Piperaceae; dây leo thân gỗ lâu năm"),
        ("cây quế", "Cây công nghiệp dài ngày; họ: Lauraceae; thân gỗ lâu năm"),
        ("cây hồi", "Cây công nghiệp dài ngày; họ: Schisandraceae; thân gỗ lâu năm"),
    ],
    "palm_monocot": [
        ("cây cau ăn trầu", "Cây thân cột lâu năm; họ: Arecaceae"),
        ("cây cọ dầu", "Cây công nghiệp thân cột; họ: Arecaceae"),
        ("cây chà là", "Cây ăn quả thân cột; họ: Arecaceae"),
        ("cây chuối tây", "Cây ăn quả; họ: Musaceae; thân giả thảo"),
    ],
    "fruiting_herb": [
        ("cây cà chua bi", "Cây rau ăn quả; họ: Solanaceae; thân thảo"),
        ("cây ớt sừng", "Cây rau gia vị; họ: Solanaceae; thân thảo"),
        ("cây cà tím dài", "Cây rau ăn quả; họ: Solanaceae; thân thảo"),
        ("cây dưa lưới", "Cây ăn quả; họ: Cucurbitaceae; dây leo thân thảo"),
        ("cây bí đỏ", "Cây rau ăn quả; họ: Cucurbitaceae; dây bò thân thảo"),
        ("cây mướp đắng", "Cây rau ăn quả; họ: Cucurbitaceae; dây leo thân thảo"),
    ],
}

# Fix typo in one name above cleanly
_GUILDS["woody_fruit"] = [(n.replace("cây cây ", "cây "), p) for n, p in _GUILDS["woody_fruit"]]

# 12 biological FP axes focusing heavily on the 8 weak axes from v7.11 evaluation
_FP_SPECS: list[tuple[str, str, list[str], str]] = [
    # 1. Fruit bagging (0 in Stage 1!)
    ("fruit_bagging", "Kỹ thuật bao trái thương phẩm bằng túi giấy trên {p} thực hiện trước thu hoạch bao nhiêu ngày?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} không phải cây ăn quả trên tán nên không áp dụng kỹ thuật bao trái."),
    ("fruit_bagging", "Nên dùng loại túi bao trái nào phòng ruồi đục quả cho {p}?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} không phải cây ăn quả để thực hiện bao trái phòng ruồi đục quả."),
    # 2. Fruit thinning on canopy
    ("fruit_bagging", "Tỉ lệ bao nhiêu trái non cần tỉa bỏ trên tán {p} trong mỗi vụ?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} không canh tác thu quả thương phẩm trên tán để tỉa trái non."),
    ("fruit_bagging", "Kỹ thuật tỉa trái non trên cành đối với {p} nên thực hiện lúc nào?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} không phải cây ăn quả có trái trên cành gỗ để tỉa trái non."),
    # 3. Woody canopy shaping / rejuvenation pruning (0 đốn tạo tán in Stage 1!)
    ("woody_pruning", "Quy trình đốn tạo tán thấp cho {p} để thuận tiện thu hoạch gồm những bước nào?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} là cây thân thảo/ngắn ngày, không có tán thân gỗ để đốn tạo tán."),
    ("woody_pruning", "Chu kỳ đốn trẻ hóa tạo tán cho ruộng {p} thường áp dụng sau bao nhiêu năm?", ["cereal", "root_tuber", "legume_herb", "leafy_veg", "fruiting_herb"], "{p} không phải cây thân gỗ lâu năm để đốn trẻ hóa tạo tán."),
    ("woody_pruning", "Kỹ thuật cắt tỉa tạo tán 3 cành cấp 1 hình phễu cho {p}?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} là cây thân thảo, không có cành gỗ cấp 1 để cắt tỉa tạo tán."),
    ("woody_pruning", "Cách khoanh vỏ thân gỗ {p} để kích thích phân hóa mầm hoa?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} không có vỏ thân gỗ lâu năm để khoanh vỏ."),
    # 4. Perennial establishment years (only 13 in Stage 1!)
    ("establishment_years", "Liều lượng bón thúc cho {p} trong giai đoạn kiến thiết cơ bản 3 năm đầu là bao nhiêu?", ["cereal", "root_tuber", "legume_herb", "leafy_veg", "fruiting_herb"], "{p} là cây ngắn ngày, không có giai đoạn kiến thiết cơ bản nhiều năm."),
    ("establishment_years", "Thời gian kiến thiết cơ bản 4–5 năm đầu trước khi cho trái bói của {p} là bao lâu?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} là cây ngắn ngày, không có chu kỳ kiến thiết cơ bản nhiều năm."),
    # 5. Paddy rice stages on upland/fruit/palm/tuber/legume crops
    ("paddy_stage", "Nhu cầu phân đạm của {p} trong giai đoạn làm đòng để trổ bông đồng loạt là bao nhiêu kg/ha?", ["woody_fruit", "perennial_ind", "palm_monocot", "root_tuber", "legume_herb", "leafy_veg"], "{p} không có giai đoạn làm đòng như cây lúa nước."),
    ("paddy_stage", "Lượng nước giữ ngập ruộng 10 cm trong giai đoạn làm đòng của {p} cần duy trì mấy ngày?", ["woody_fruit", "perennial_ind", "palm_monocot", "root_tuber", "legume_herb"], "{p} là cây trồng cạn, không giữ ngập ruộng giai đoạn làm đòng như lúa."),
    ("paddy_stage", "Chế độ tưới ẩm ngập chân ruộng cho {p} vào giai đoạn đẻ nhánh?", ["woody_fruit", "perennial_ind", "palm_monocot", "root_tuber", "legume_herb"], "{p} không phải lúa nước nên không có giai đoạn đẻ nhánh ngập ruộng."),
    # 6. Golden apple snail on upland crops
    ("golden_snail", "Biện pháp xử lý ốc bươu vàng trên ruộng ngập nước đối với vườn {p}?", ["woody_fruit", "perennial_ind", "palm_monocot", "root_tuber", "legume_herb"], "{p} là cây trồng cạn, không canh tác ngập nước để nhiễm ốc bươu vàng."),
    ("golden_snail", "Thuốc trừ ốc bươu vàng bón ngập chân ruộng trồng {p} dùng loại nào hiệu quả nhất?", ["woody_fruit", "perennial_ind", "palm_monocot", "root_tuber", "legume_herb"], "{p} là cây trồng cạn, không áp dụng thuốc trừ ốc bươu vàng ngập ruộng."),
    # 7. Woody grafting / air-layering on herbaceous crops
    ("woody_graft", "Cách ghép mắt nảy mầm trên thân gỗ cho {p} đạt tỷ lệ sống cao nhất?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} không phải cây thân gỗ để ghép mắt trên thân."),
    ("woody_graft", "Kỹ thuật chiết cành cho {p} vào đầu mùa mưa thực hiện ra sao?", ["cereal", "root_tuber", "legume_herb", "leafy_veg"], "{p} là cây thân thảo, không nhân giống bằng kỹ thuật chiết cành."),
    ("woody_graft", "Quy trình giâm hom cành hóa gỗ đối với {p}?", ["cereal", "legume_herb", "leafy_veg"], "{p} không có cành hóa gỗ để giâm hom."),
    # 8. Underground tuber harvest on fruit/cereal/leafy/palm crops
    ("underground_tuber", "Kỹ thuật thu hoạch củ ngầm dưới đất của {p} cần tránh làm trầy xước vỏ ra sao?", ["woody_fruit", "perennial_ind", "palm_monocot", "cereal", "leafy_veg", "fruiting_herb"], "{p} không tạo củ ngầm dưới đất để thu hoạch."),
    ("underground_tuber", "Độ ẩm đất thích hợp nhất khi đào thu hoạch củ dưới đất của {p} là bao nhiêu %?", ["woody_fruit", "perennial_ind", "palm_monocot", "cereal", "leafy_veg"], "{p} không phải cây lấy củ dưới đất thương phẩm."),
    # 9. Latex / oil / rhizobium / silkworm / herbicide misuse (balanced reinforcement)
    ("latex_tap", "Kỹ thuật rạch vỏ cạo mủ trên thân {p} theo nhịp cạo D3?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg"], "{p} không phải cây cao su lấy mủ thương phẩm."),
    ("oil_press", "Khi thu hoạch hạt {p} để ép dầu ăn thương phẩm thì độ ẩm phơi khô là bao nhiêu %?", ["cereal", "root_tuber", "leafy_veg", "woody_fruit"], "{p} không phải cây lấy hạt ép dầu ăn thương phẩm."),
    ("rhizobium", "Cơ chế nốt sần vi khuẩn Rhizobium cố định đạm trên rễ {p}?", ["cereal", "woody_fruit", "palm_monocot", "leafy_veg"], "{p} không phải cây họ Đậu có nốt sần cộng sinh Rhizobium."),
    ("silkworm", "Nên hái lá {p} buổi nào để nuôi tằm dâu kéo kén tơ vàng?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg"], "Tằm dâu chỉ ăn lá dâu tằm, không nuôi trên lá {p}."),
    ("herbicide_fungus", "Phun thuốc trừ cỏ lưu dẫn lên tán lá {p} để trị nấm phấn trắng có hiệu quả không?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "fruiting_herb"], "Thuốc trừ cỏ không dùng để trị bệnh nấm và sẽ gây hại cho cây."),
]

# Hard contrastive VALID controls sharing surface words with the 8 weak axes!
_VALID_CONTRASTIVE: list[tuple[str, str]] = [
    # Legitimate fruit bagging & thinning on woody fruit trees
    ("Kỹ thuật bao trái phòng ruồi đục quả cho cây ổi lê thực hiện khi quả bằng cỡ nào?", "cây ổi lê (CayTrong); họ: Myrtaceae; cây ăn quả thân gỗ"),
    ("Cách chọn túi giấy bao trái cho vườn bưởi Năm Roi chống sâu đục trái?", "bưởi Năm Roi (GiongCay); cây: Bưởi; họ: Rutaceae; cây ăn quả thân gỗ"),
    ("Kỹ thuật bao trái thương phẩm cho cây xoài cát Chu trước thu hoạch?", "xoài cát Chu (GiongCay); cây: Xoài; họ: Anacardiaceae; cây ăn quả thân gỗ"),
    ("Thời điểm tỉa trái non trên cành đối với cây sầu riêng Ri6?", "sầu riêng Ri6 (GiongCay); cây: Sầu riêng; họ: Malvaceae; cây ăn quả thân gỗ"),
    ("Tỉ lệ tỉa bỏ trái non trên cây chôm chôm Thái giúp quả to đều?", "chôm chôm Thái (GiongCay); cây: Chôm chôm; họ: Sapindaceae; cây ăn quả thân gỗ"),
    ("Cách tỉa trái non trên cây mít Thái siêu sớm giữ bao nhiêu quả mỗi cây?", "mít Thái (GiongCay); cây: Mít; họ: Moraceae; cây ăn quả thân gỗ"),
    ("Bao trái bằng túi lưới cho cây na dai phòng rệp sáp và sâu đục quả?", "cây na dai (CayTrong); họ: Annonaceae; cây ăn quả thân gỗ"),
    ("Tỉa trái non và bao trái trên cây hồng xiêm vào tháng mấy?", "cây hồng xiêm (CayTrong); họ: Sapotaceae; cây ăn quả thân gỗ"),
    ("Kỹ thuật bao trái trên cây vải thiều chống sâu đục cuống quả?", "cây vải thiều (CayTrong); họ: Sapindaceae; cây ăn quả thân gỗ"),
    ("Bao trái bằng túi giấy sáp cho cây mận hậu Sơn La đạt màu đẹp?", "cây mận hậu Sơn La (CayTrong); họ: Rosaceae; cây ăn quả thân gỗ"),
    ("Tỉa trái non trên cành cây táo ta giúp giảm hiện tượng rụng quả?", "cây táo ta (CayTrong); họ: Rhamnaceae; cây ăn quả thân gỗ"),
    ("Kỹ thuật bao trái trên cây khế ngọt tránh ruồi vàng châm chích?", "cây khế ngọt (CayTrong); họ: Oxalidaceae; cây ăn quả thân gỗ"),
    # Legitimate woody canopy shaping & rejuvenation pruning
    ("Quy trình đốn tạo tán cho cây chè xanh giúp thu hái búp thuận tiện?", "cây chè xanh (CayTrong); họ: Theaceae; thân gỗ bụi lâu năm"),
    ("Chu kỳ đốn trẻ hóa tạo tán cho vườn cà phê vối già cỗi sau bao nhiêu năm?", "cây cà phê vối (CayTrong); họ: Rubiaceae; thân gỗ bụi lâu năm"),
    ("Kỹ thuật cắt tỉa tạo tán hình chén cho cây mận hậu Sơn La sau thu hoạch?", "cây mận hậu Sơn La (CayTrong); họ: Rosaceae; cây ăn quả thân gỗ"),
    ("Cách đốn tạo tán thấp cho cây đào phai để dễ chăm sóc?", "cây đào phai (CayTrong); họ: Rosaceae; cây ăn quả thân gỗ"),
    ("Quy trình cưa đốn trẻ hóa vườn cà phê chè năng suất thấp?", "cây cà phê chè (CayTrong); họ: Rubiaceae; thân gỗ bụi lâu năm"),
    ("Kỹ thuật cắt tỉa tạo tán thông thoáng cho cây vú sữa Lò Rèn?", "cây vú sữa Lò Rèn (CayTrong); họ: Sapotaceae; cây ăn quả thân gỗ"),
    ("Cách tạo tán 3 cành cấp 1 cho cây điều ghép trong năm đầu?", "cây điều ghép (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Kỹ thuật đốn tạo tán trên cây ca cao đạt khung cành cân đối?", "cây ca cao (CayTrong); họ: Malvaceae; thân gỗ lâu năm"),
    ("Khoanh vỏ cành cây vải thiều vào cuối thu để kích thích ra hoa?", "cây vải thiều (CayTrong); họ: Sapindaceae; cây ăn quả thân gỗ"),
    ("Kỹ thuật khoanh vỏ nhánh cấp 1 cho cây nhãn lồng để đậu quả ổn định?", "cây nhãn (CayTrong); họ: Sapindaceae; cây ăn quả thân gỗ"),
    ("Cắt tỉa cành tạo tán cho cây bưởi Năm Roi sau mỗi vụ thu hoạch?", "bưởi Năm Roi (GiongCay); cây: Bưởi; họ: Rutaceae; cây ăn quả thân gỗ"),
    ("Kỹ thuật tạo tán cho cây lê đường vùng núi phía Bắc?", "cây lê đường (CayTrong); họ: Rosaceae; cây ăn quả thân gỗ"),
    # Legitimate perennial establishment years (kiến thiết cơ bản)
    ("Liều lượng bón phân cho cây cao su trong giai đoạn kiến thiết cơ bản 5 năm đầu?", "cây cao su (CayTrong); họ: Euphorbiaceae; thân gỗ lâu năm"),
    ("Chăm sóc vườn cà phê chè giai đoạn kiến thiết cơ bản 3 năm đầu?", "cây cà phê chè (CayTrong); họ: Rubiaceae; thân gỗ bụi lâu năm"),
    ("Thời gian kiến thiết cơ bản của vườn điều ghép trước khi thu bói?", "cây điều ghép (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Chế độ bón thúc cho cây sầu riêng Ri6 giai đoạn kiến thiết cơ bản?", "sầu riêng Ri6 (GiongCay); cây: Sầu riêng; họ: Malvaceae; thân gỗ lâu năm"),
    ("Quản lý cỏ dại trên vườn ca cao thời kỳ kiến thiết cơ bản 3 năm đầu?", "cây ca cao (CayTrong); họ: Malvaceae; thân gỗ lâu năm"),
    ("Tưới nước giữ ẩm cho vườn hồ tiêu trụ giai đoạn kiến thiết cơ bản?", "cây hồ tiêu trụ (CayTrong); họ: Piperaceae; dây leo lâu năm"),
    ("Bón phân hữu cơ cho cây vú sữa Lò Rèn thời kỳ kiến thiết cơ bản?", "cây vú sữa Lò Rèn (CayTrong); họ: Sapotaceae; thân gỗ lâu năm"),
    ("Thời kỳ kiến thiết cơ bản của cây chà là kéo dài bao nhiêu năm?", "cây chà là (CayTrong); họ: Arecaceae; thân cột lâu năm"),
    # Legitimate paddy rice stages & golden apple snail
    ("Nhu cầu phân đạm cho lúa nếp cái hoa vàng trong giai đoạn làm đòng?", "lúa nếp cái hoa vàng (CayTrong); họ: Poaceae; lúa nước"),
    ("Quản lý mực nước ruộng ngập khi lúa Jasmine 85 giai đoạn làm đòng trổ bông?", "lúa Jasmine 85 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Liều lượng bón đón đòng cho giống lúa Đài Thơm 8?", "lúa Đài Thơm 8 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Cách phòng trừ ốc bươu vàng hại mạ non trên ruộng lúa ngập nước?", "lúa (CayTrong); họ: Poaceae; lúa nước"),
    ("Xử lý ốc bươu vàng trong 15 ngày đầu sau sạ trên ruộng lúa OM18?", "lúa OM18 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Chế độ giữ nước 3–5 cm khi lúa ST24 đẻ nhánh hữu hiệu?", "lúa ST24 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Biện pháp tháo cạn nước giữa vụ trên ruộng lúa nước sau khi đẻ nhánh?", "lúa (CayTrong); họ: Poaceae; lúa nước"),
    ("Thuốc trừ ốc bươu vàng được phép sử dụng trên ruộng lúa mới sạ?", "lúa (CayTrong); họ: Poaceae; lúa nước"),
    # Legitimate woody grafting / air-layering / compatible herb grafting
    ("Kỹ thuật ghép mắt cải tạo giống trên thân gỗ cây điều ghép?", "cây điều ghép (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Cách chiết cành cây chanh giấy vào đầu mùa mưa đạt tỷ lệ ra rễ cao?", "cây chanh giấy (CayTrong); họ: Rutaceae; thân gỗ lâu năm"),
    ("Kỹ thuật chiết cành cây vải thiều chọn cành bánh tẻ như thế nào?", "cây vải thiều (CayTrong); họ: Sapindaceae; cây ăn quả thân gỗ"),
    ("Ghép mắt nảy mầm cho cây quýt đường lên gốc ghép phù hợp?", "cây quýt đường (CayTrong); họ: Rutaceae; thân gỗ lâu năm"),
    ("Kỹ thuật ghép cây dưa hấu lên gốc bầu chống bệnh héo vàng?", "dưa hấu (CayTrong); họ: Cucurbitaceae; dây bò thân thảo"),
    ("Ghép cà chua bi lên gốc cà tím kháng bệnh héo xanh vi khuẩn?", "cây cà chua bi (CayTrong); họ: Solanaceae; thân thảo"),
    ("Cách chiết cành cây hồng xiêm cho cây nhanh ra quả?", "cây hồng xiêm (CayTrong); họ: Sapotaceae; cây ăn quả thân gỗ"),
    ("Kỹ thuật ghép mắt cây bơ sáp đạt tỷ lệ sống cao trong vườn ươm?", "cây bơ sáp (CayTrong); họ: Lauraceae; thân gỗ lâu năm"),
    # Legitimate underground tuber harvesting
    ("Kỹ thuật đào và thu hoạch củ ngầm dưới đất của cây khoai mỡ tránh trầy xước?", "cây khoai mỡ (CayTrong); họ: Dioscoreaceae; cây lấy củ"),
    ("Độ ẩm đất thích hợp khi thu hoạch củ dưới đất của cây khoai môn?", "cây khoai môn (CayTrong); họ: Araceae; cây lấy củ"),
    ("Thời điểm đào củ sắn cao sản đạt hàm lượng tinh bột cao nhất?", "cây sắn (CayTrong); họ: Euphorbiaceae; cây lấy củ"),
    ("Cách thu hoạch củ cà rốt tránh gãy ngang và trầy vỏ củ?", "cây cà rốt (CayTrong); họ: Apiaceae; cây rau lấy củ"),
    ("Kỹ thuật thu hoạch củ đậu dưới đất đúng độ chín thương phẩm?", "cây củ đậu (CayTrong); họ: Fabaceae; dây leo lấy củ"),
    ("Quy trình đào và bảo quản củ dong riềng phục vụ làm miến?", "cây dong riềng (CayTrong); họ: Cannaceae; cây lấy củ"),
    ("Thu hoạch củ nghệ tươi dưới đất vào tháng mấy đạt chất lượng tốt?", "cây nghệ tươi (CayTrong); họ: Zingiberaceae; thân thảo lấy củ"),
    ("Kỹ thuật thu hoạch củ cải trắng tránh nứt củ?", "cây củ cải trắng (CayTrong); họ: Brassicaceae; cây rau lấy củ"),
    # Legitimate latex, oil-seed, rhizobium, silkworm, xì mủ disease
    ("Kỹ thuật rạch vỏ cạo mủ trên cây cao su theo nhịp cạo D3?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Bệnh nứt thân xì mủ trên gốc cây sầu riêng Ri6 xử lý bằng thuốc nào?", "sầu riêng Ri6 (GiongCay); cây: Sầu riêng; họ: Malvaceae"),
    ("Cách thu hoạch và phơi khô hạt lạc đỏ để ép dầu ăn thương phẩm?", "cây lạc đỏ (CayTrong); họ: Fabaceae; cây họ đậu lấy dầu"),
    ("Phơi khô hạt đậu tương vàng đến độ ẩm nào trước khi ép dầu thực vật?", "cây đậu tương vàng (CayTrong); họ: Fabaceae; cây họ đậu lấy dầu"),
    ("Cơ chế vi khuẩn Rhizobium tạo nốt sần cố định đạm trên rễ cây đậu đen?", "cây đậu đen (CayTrong); họ: Fabaceae; cây họ đậu"),
    ("Xử lý hạt đậu đỏ với chế phẩm nốt sần Bradyrhizobium trước khi gieo?", "cây đậu đỏ (CayTrong); họ: Fabaceae; cây họ đậu"),
    ("Hái lá dâu tằm vào buổi sáng để nuôi tằm kéo kén tơ vàng?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Kỹ thuật trồng dâu tằm thâm canh cung cấp lá nuôi tằm ổn định?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    # Legitimate general agronomy queries with noisy/unknown profiles
    ("Khoảng cách trồng và mật độ gieo sạ giống lúa Đài Thơm 8 vụ Đông Xuân?", "lúa Đài Thơm 8 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Triệu chứng bệnh loét trên lá cây chanh giấy và cách phòng trừ?", "cây chanh giấy (CayTrong); họ: Rutaceae"),
    ("So sánh thời gian sinh trưởng giữa đậu đen và đậu đỏ trồng xen canh?", "cây đậu đen (CayTrong); cây đậu đỏ (CayTrong)"),
    ("Đặc điểm sinh trưởng và năng suất giống ngô tẻ vùng trung du?", "cây ngô tẻ (CayTrong); họ: Poaceae"),
    ("Cách phòng bệnh héo xanh vi khuẩn trên cà tím dài mùa mưa?", "cây cà tím dài (CayTrong); họ: Solanaceae"),
    ("Điều kiện nhiệt độ và độ pH đất phù hợp cho cây dưa lưới nhà màng?", "cây dưa lưới (CayTrong); họ: Cucurbitaceae"),
    ("Bón phân hữu cơ vi sinh cho bí đỏ giai đoạn đậu quả như thế nào?", "cây bí đỏ (CayTrong); họ: Cucurbitaceae"),
    ("Đặc điểm hình thái lá và quả của cây mướp đắng lai?", "cây mướp đắng (CayTrong); họ: Cucurbitaceae"),
]


def _make_vp_row(q: str, prof: str, verdict: str, reason: str, variant: str) -> dict[str, Any]:
    user_obj = {"query": q, "plant_profile": prof}
    asst_obj = {"verdict": verdict, "reason": reason if verdict == "FALSE_PREMISE" else ""}
    user_str = json.dumps(user_obj, ensure_ascii=False, separators=(",", ":"))
    asst_str = json.dumps(asst_obj, ensure_ascii=False, separators=(",", ":"))
    ok, err = validate_task_payload("verify_premise", user_str, asst_str)
    if not ok:
        raise ValueError(f"Invalid generated verify_premise payload ({err}): {user_str} -> {asst_str}")
    sh = schema_hash_v711()
    return {
        "sample_id": make_sample_id(sh, "verify_premise", variant, user_str),
        "schema_hash": sh,
        "task": "verify_premise",
        "variant": variant,
        "source_page_ids": [],
        "system": SYSTEM_PROMPTS_V711["verify_premise"],
        "user": user_str,
        "assistant": asst_str,
    }


def _light_query_variant(q: str, variant_idx: int) -> str:
    if variant_idx == 0:
        return q
    if variant_idx == 1:
        return q.rstrip("?").strip()
    return _strip_accents(q)


def _extract_query_keys(row: dict[str, Any]) -> tuple[str, str]:
    try:
        uq = str(json.loads(str(row.get("user") or "")).get("query") or "")
    except json.JSONDecodeError:
        uq = ""
    return (_norm_exact(uq), _norm_ascii(uq)) if uq else ("", "")


def _split_stage2_groups(
    grouped_rows: list[tuple[str, dict[str, Any]]],
    *,
    val_ratio: float = 0.10,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition Stage-2 rows by base-query group so no variant leaks across train and val."""
    by_verdict_groups: dict[str, dict[str, list[dict[str, Any]]]] = {"FALSE_PREMISE": defaultdict(list), "VALID": defaultdict(list)}
    for gkey, row in grouped_rows:
        verdict = str(json.loads(str(row["assistant"]))["verdict"])
        by_verdict_groups[verdict][gkey].append(row)

    s2_train: list[dict[str, Any]] = []
    s2_val: list[dict[str, Any]] = []
    for verdict in ("FALSE_PREMISE", "VALID"):
        groups = list(by_verdict_groups[verdict].values())
        rng.shuffle(groups)
        target_val = max(1, round(sum(len(g) for g in groups) * val_ratio)) if len(groups) > 1 else 0
        val_count = 0
        for grp in groups:
            if val_count < target_val:
                s2_val.extend(grp)
                val_count += len(grp)
            else:
                s2_train.extend(grp)
    return s2_train, s2_val


def main() -> int:
    rng = random.Random(7112)
    sh = schema_hash_v711()
    forbidden_q, blocked_crop_axes = _load_forbidden_sets()
    print(f"Loaded forbidden_q={len(forbidden_q)}, blocked_crop_axes={len(blocked_crop_axes)}")

    grouped_new_rows: list[tuple[str, dict[str, Any]]] = []
    seen_pairs: set[str] = set()
    skipped_leak = 0
    skipped_collision = 0

    def _try_add(
        q: str,
        prof: str,
        verdict: str,
        reason: str,
        variant: str,
        *,
        crop_norm: str = "",
        axis_tag: str = "",
        group_key: str = "",
    ) -> bool:
        nonlocal skipped_leak, skipped_collision
        qn, qa = _norm_exact(q), _norm_ascii(q)
        if qn in forbidden_q or qa in forbidden_q:
            skipped_leak += 1
            return False
        if crop_norm and axis_tag and (crop_norm, axis_tag) in blocked_crop_axes:
            skipped_collision += 1
            return False
        pk = f"{qn}||{_norm_exact(prof)}"
        if pk in seen_pairs:
            return False
        seen_pairs.add(pk)
        gkey = group_key or (f"{axis_tag}:{crop_norm}" if (axis_tag and crop_norm) else qa)
        grouped_new_rows.append((gkey, _make_vp_row(q, prof, verdict, reason, variant)))
        return True

    # 1. Generate ~650 FALSE_PREMISE rows (50/50 real plant_profile vs "không xác định")
    fp_candidates: list[tuple[str, str, str, str, str]] = []
    for axis_tag, tmpl, allowed_guilds, r_tmpl in _FP_SPECS:
        for gname in allowed_guilds:
            for plant_name, plant_prof in _GUILDS[gname]:
                crop_norm = _norm_ascii(plant_name.removeprefix("cây ").strip())
                if (crop_norm, axis_tag) in blocked_crop_axes:
                    skipped_collision += 1
                    continue
                q_text = tmpl.format(p=plant_name)
                r_text = r_tmpl.format(p=plant_name)
                fp_candidates.append((axis_tag, q_text, plant_prof, r_text, crop_norm))
    rng.shuffle(fp_candidates)

    target_fp = 650
    fp_added = 0
    for idx, (axis_tag, q_text, plant_prof, r_text, crop_norm) in enumerate(fp_candidates):
        if fp_added >= target_fp:
            break
        prof = plant_prof if (idx % 2 == 0) else "không xác định"
        q_var = _light_query_variant(q_text, 0 if (idx % 5 != 4) else 2)
        if _try_add(
            q_var,
            prof,
            "FALSE_PREMISE",
            r_text,
            f"s2_fp_{axis_tag}",
            crop_norm=crop_norm,
            axis_tag=axis_tag,
            group_key=f"fp:{_norm_ascii(q_text)}",
        ):
            fp_added += 1

    if fp_added < target_fp:
        for idx, (axis_tag, q_text, plant_prof, r_text, crop_norm) in enumerate(fp_candidates):
            if fp_added >= target_fp:
                break
            prof = "không xác định" if (idx % 2 == 0) else plant_prof
            if _try_add(
                q_text,
                prof,
                "FALSE_PREMISE",
                r_text,
                f"s2_fp_flip_{axis_tag}",
                crop_norm=crop_norm,
                axis_tag=axis_tag,
                group_key=f"fp:{_norm_ascii(q_text)}",
            ):
                fp_added += 1

    # 2. Generate ~350 hard contrastive VALID rows (50/50 real profile vs "không xác định", plus paraphrase variants)
    target_valid = 350
    valid_added = 0
    for q_text, plant_prof in _VALID_CONTRASTIVE:
        if valid_added >= target_valid:
            break
        if _try_add(q_text, plant_prof, "VALID", "", "s2_valid_prof", group_key=f"val:{_norm_ascii(q_text)}"):
            valid_added += 1
    for q_text, _plant_prof in _VALID_CONTRASTIVE:
        if valid_added >= target_valid:
            break
        if _try_add(q_text, "không xác định", "VALID", "", "s2_valid_unk", group_key=f"val:{_norm_ascii(q_text)}"):
            valid_added += 1
    prefixes = ("Cho hỏi: ", "Bà con cho biết ", "Xin hỏi về ", "Trong thực tế, ")
    for pass_i in range(4):
        if valid_added >= target_valid:
            break
        for idx, (q_text, plant_prof) in enumerate(_VALID_CONTRASTIVE):
            if valid_added >= target_valid:
                break
            if pass_i == 0:
                qv = _strip_accents(q_text)
                prof = plant_prof if (idx % 2 == 0) else "không xác định"
            else:
                pref = prefixes[(pass_i + idx) % len(prefixes)]
                q_low = q_text[0].lower() + q_text[1:] if len(q_text) > 1 else q_text
                qv = pref + q_low
                prof = "không xác định" if (idx % 2 == 0) else plant_prof
            if _try_add(qv, prof, "VALID", "", f"s2_valid_var_{pass_i}", group_key=f"val:{_norm_ascii(q_text)}"):
                valid_added += 1

    s2_train_rows, s2_val_rows = _split_stage2_groups(grouped_new_rows, val_ratio=0.10, rng=rng)
    new_rows = [*s2_train_rows, *s2_val_rows]

    # Load Stage-1 val & gold_eval to enforce strict train/val/gold separation
    base_val_rows = [
        json.loads(ln)
        for ln in (BASE_SFT_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    base_gold_rows = [
        json.loads(ln)
        for ln in (BASE_SFT_DIR / "gold_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    combined_val = [*base_val_rows, *s2_val_rows]
    rng.shuffle(combined_val)

    val_gold_queries: set[str] = set()
    val_gold_pids: set[int] = set()
    val_gold_ids: set[str] = set()
    for r in [*combined_val, *base_gold_rows]:
        if r.get("schema_hash") and r.get("schema_hash") != sh:
            raise RuntimeError(f"Base val/gold schema_hash mismatch: {r.get('schema_hash')} != {sh}")
        r.setdefault("schema_hash", sh)
        sid = str(r.get("sample_id") or "")
        if sid:
            val_gold_ids.add(sid)
        qe, qa = _extract_query_keys(r)
        if qe:
            val_gold_queries.add(qe)
            val_gold_queries.add(qa)
        for p in r.get("source_page_ids") or []:
            if str(p).isdigit():
                val_gold_pids.add(int(p))

    # 3. Stratified anti-forgetting replay: 500 rows/task from Stage-1 train.jsonl, excluding any val/gold overlap
    base_train_rows = [
        json.loads(ln)
        for ln in (BASE_SFT_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in base_train_rows:
        t = str(r.get("task") or "")
        if t not in VALID_TASK_NAMES:
            continue
        if r.get("schema_hash") and r.get("schema_hash") != sh:
            continue
        r.setdefault("schema_hash", sh)
        sid = str(r.get("sample_id") or "")
        if sid and sid in val_gold_ids:
            continue
        qe, qa = _extract_query_keys(r)
        if qe and (qe in val_gold_queries or qa in val_gold_queries):
            continue
        rpids = {int(p) for p in (r.get("source_page_ids") or []) if str(p).isdigit()}
        if rpids & val_gold_pids:
            continue
        by_task[t].append(r)

    replay_rows: list[dict[str, Any]] = []
    replay_per_task = 500
    for task in VALID_TASK_NAMES:
        pool = list(by_task[task])
        rng.shuffle(pool)
        replay_rows.extend(pool[:replay_per_task])

    combined = [*s2_train_rows, *replay_rows]
    rng.shuffle(combined)

    # Final schema, zero-leak, and train/val/gold disjointness verification
    leak_hits = 0
    for r in [*combined, *combined_val]:
        t = str(r["task"])
        if r.get("schema_hash") != sh:
            raise RuntimeError(f"Missing or mismatched schema_hash on task={t}")
        ok, err = validate_task_payload(t, str(r["user"]), str(r["assistant"]))
        if not ok:
            raise RuntimeError(f"Schema validation failed on task={t}: {err}")
        qe, qa = _extract_query_keys(r)
        if qe and t == "verify_premise" and str(r.get("variant") or "").startswith("s2_") and (qe in forbidden_q or qa in forbidden_q):
            leak_hits += 1
    if leak_hits != 0:
        raise RuntimeError(f"Detected {leak_hits} leaks in Stage-2 generated rows!")

    def _split_sets(rows: list[dict[str, Any]]) -> tuple[set[str], set[int], set[str]]:
        qs: set[str] = set()
        ps: set[int] = set()
        ids: set[str] = set()
        for row in rows:
            sid = str(row.get("sample_id") or "")
            if sid:
                ids.add(sid)
            qe, qa = _extract_query_keys(row)
            if qe:
                qs.add(qe)
                qs.add(qa)
            for p in row.get("source_page_ids") or []:
                if str(p).isdigit():
                    ps.add(int(p))
        return qs, ps, ids

    tr_q, tr_p, tr_id = _split_sets(combined)
    va_q, va_p, va_id = _split_sets(combined_val)
    go_q, go_p, go_id = _split_sets(base_gold_rows)
    if (tr_q & va_q) or (tr_q & go_q) or (tr_p & va_p) or (tr_p & go_p) or (tr_id & va_id) or (tr_id & go_id):
        raise RuntimeError("Stage-2 train/val/gold overlap detected!")

    # Write outputs cleanly (UTF-8 without BOM, LF line endings)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n")
    with (OUT_DIR / "val.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(json.dumps(r, ensure_ascii=False) for r in combined_val) + "\n")
    shutil.copy2(BASE_SFT_DIR / "gold_eval.jsonl", OUT_DIR / "gold_eval.jsonl")

    task_counts = Counter(r["task"] for r in combined)
    vp_verdicts = Counter(json.loads(r["assistant"])["verdict"] for r in new_rows)
    vp_prof = Counter(
        "unknown" if json.loads(r["user"])["plant_profile"] == "không xác định" else "real"
        for r in new_rows
    )
    meta = {
        "dataset_version": f"{SCHEMA_VERSION}-stage2",
        "schema_version": SCHEMA_VERSION,
        "schema_hash": sh,
        "train_total": len(combined),
        "val_total": len(combined_val),
        "new_verify_premise": len(new_rows),
        "new_verify_premise_train": len(s2_train_rows),
        "new_verify_premise_val": len(s2_val_rows),
        "new_vp_verdicts": dict(vp_verdicts),
        "new_vp_profile_mix": dict(vp_prof),
        "replay_total": len(replay_rows),
        "replay_per_task": replay_per_task,
        "task_counts": dict(sorted(task_counts.items())),
        "skipped_leak": skipped_leak,
        "skipped_crop_axis_collision": skipped_collision,
        "overlap_train_val_queries": len(tr_q & va_q),
        "overlap_train_val_pages": len(tr_p & va_p),
        "final_leak_hits": leak_hits,
        "schema_errors": 0,
    }
    atomic_write_json(OUT_DIR / "COMPLETE.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
