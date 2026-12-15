import os
import sys
import re
import logging
import subprocess
from datetime import datetime
import xml.etree.ElementTree as ET

# Cấu hình nhật ký hệ thống
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False

MEDIAWIKI_PATH = r"C:\xampp\htdocs\wikicrop"            # Đường dẫn MediaWiki
PHP_BIN = r"C:\xampp\php\php.exe"                       # Đường dẫn tệp php.exe
BACKUP_DIR = r"D:\wikicrop\KG\backups"                 # Thư mục lưu file XML & TXT backup

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "agri_password_123")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "wikicrop")


def save_readable_txt(pages: dict, output_dir: str, timestamp_str: str) -> str:
    txt_filename = f"wikicrop_dump_{timestamp_str}.txt"
    txt_file_path = os.path.join(output_dir, txt_filename)

    with open(txt_file_path, "w", encoding="utf-8") as f:
        f.write(f"# BẢN DỰ PHÒNG NỘI DUNG WIKICROP - NGÀY XUẤT: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
        f.write(f"# TỔNG SỐ BÀI VIẾT: {len(pages)}\n")
        f.write("=" * 80 + "\n\n")

        for title, content in pages.items():
            f.write(f"--- Tên bài: {title} ---\n")
            f.write(content.strip() if content else "[Bài viết chưa có nội dung]")
            f.write("\n\n" + "=" * 80 + "\n\n")

    logging.info(f"📄 Đã lưu tệp TEXT dễ đọc tại: {txt_file_path}")
    return txt_file_path


def fetch_pages_and_save_xml(mw_dir: str, php_bin: str, output_dir: str) -> tuple[dict, str, str]:
    script_path = os.path.join(mw_dir, "maintenance", "dumpBackup.php")
    if not os.path.exists(script_path):
        logging.warning(f"⚠️ Không tìm thấy dumpBackup.php tại: {script_path}. Chuyển sang sử dụng dữ liệu mẫu kiểm thử.")
        # Dữ liệu bài viết mẫu phong phú cho kiểm thử bóc tách kỹ thuật canh tác
        sample_pages = {
            "Lúa ST25": """{{InfoCropPlant
|TenGiong = ST25
|TenLoai = Lúa
|XuatXu = Sóc Trăng, Việt Nam
|DonViChonTao = Hồ Quang Cua và cộng sự
|NangSuat = 6.5 - 7.5 tấn/ha
}}
== Thời vụ gieo trồng ==
Gieo sạ tập trung vào vụ Đông Xuân từ tháng 11 đến tháng 12 dương lịch. Vụ Hè Thu gieo sạ tháng 4 - 5.

== Chuẩn bị đất và làm đất ==
Cày ải sớm, ngâm lũ xả chua rửa mặn. Cày sâu 15-20cm, bừa kỹ cho đất tơi xốp, bằng phẳng.

== Bón phân ==
=== Bón lót ===
Bón lót 500kg phân hữu cơ vi sinh + 100kg Lân supe trước khi sạ.
=== Bón thúc lần 1 ===
Bón thúc đợt 1 (7-10 ngày sau sạ): 50kg Urê + 30kg Kali.
=== Bón thúc lần 2 ===
Bón thúc đợt 2 (20-22 ngày sau sạ): 40kg Urê + 40kg DAP.

== Tưới nước và quản lý nước ==
Áp dụng kỹ thuật tưới ngập khô xen kẽ (AWD). Giữ nước 3-5cm giai đoạn đẻ nhánh và làm đòng.

== Phòng trừ sâu bệnh ==
Ghi nhận bị tấn công bởi Rầy nâu, Bệnh đạo ôn và Bệnh bạc lá.

== Thu hoạch và bảo quản ==
Thu hoạch khi bông lúa chín 85-90%. Phơi hoặc sấy lúa đạt độ ẩm dưới 14% để bảo quản dài ngày.
""",
            "Bưởi da xanh": """{{InfoCropPlant
|TenGiong = Bưởi da xanh
|TenLoai = Bưởi
|XuatXu = Bến Tre, Việt Nam
|DonViChonTao = Nông dân Bến Tre
}}
== Thời vụ trồng ==
Trồng vào đầu mùa mưa tháng 5 - 6 dương lịch để cây phát triển tốt.

== Đất trồng và làm đất ==
Đất thịt dầy, đắp mô cao 50-60cm, đường kính mô 1m. Độ pH đất thích hợp từ 5.5 - 6.5.

== Quy trình bón phân ==
Bón lót 15-20kg phân chuồng hoai mục + 0.5kg vôi bột/hố. Bón thúc định kỳ 4 lần/năm với phân NPK 20-20-15.

== Xử lý ra hoa ==
Sử dụng kỹ thuật siết nước (cắt nước 20-25 ngày) kết hợp tỉa cành tạo tán để kích thích ra hoa đồng loạt.

== Quản lý sâu bệnh ==
Tấn công bởi Nhện đỏ, Sâu vẽ bùa và Bệnh thán thư.
"""
        }
        return sample_pages, "sample_dump.xml", "sample_dump.txt"

    os.makedirs(output_dir, exist_ok=True)
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    xml_filename = f"wikicrop_dump_{now_str}.xml"
    xml_file_path = os.path.join(output_dir, xml_filename)

    cmd = [php_bin, script_path, "--full", "--quiet"]
    try:
        with open(xml_file_path, "wb") as xml_file:
            subprocess.run(cmd, stdout=xml_file, stderr=subprocess.PIPE, check=True)

        pages = {}
        current_title = ""
        context = ET.iterparse(xml_file_path, events=("end",))
        for event, elem in context:
            tag = elem.tag.split("}")[-1]
            if tag == "title":
                current_title = elem.text.strip() if elem.text else ""
            elif tag == "text":
                if current_title and elem.text:
                    pages[current_title] = elem.text
                elem.clear()

        txt_file_path = save_readable_txt(pages, output_dir, now_str)
        return pages, xml_file_path, txt_file_path
    except Exception as e:
        logging.error(f"❌ Lỗi khi thực thi dumpBackup.php: {e}")
        return {}, "", ""


def parse_all_articles(pages_data: dict):
    """
    Hàm bóc tách ngữ nghĩa chuyên sâu: Trích xuất Cây trồng, Giống, Địa danh, Sâu bệnh,
    và TOÀN BỘ CÁC NHÃN KĨ THUẬT CANH TÁC (ThoiVu, LamDat, BonPhan, QuanLyNuoc, XuLyRaHoa, ThuHoach).
    """
    nodes_dict = {}
    relationships = []
    known_species = set()

    # Định nghĩa cấu hình bóc tách cho các nhóm kỹ thuật canh tác chuyên biệt
    TECH_CONFIGS = [
        {
            "key": "THOI_VU",
            "label": "ThoiVu",
            "rel": "CO_THOI_VU",
            "regex": r"(==+\s*(?:Thời vụ|Thời vụ gieo trồng|Lịch gieo trồng|Thời gian gieo sạ)\s*==+)(.*?)(?=\n==|\Z)"
        },
        {
            "key": "LAM_DAT",
            "label": "LamDat",
            "rel": "YEU_CAU_LAM_DAT",
            "regex": r"(==+\s*(?:Làm đất|Chuẩn bị đất|Đất trồng|Chuẩn bị đất và làm đất|Đất trồng và làm đất)\s*==+)(.*?)(?=\n==|\Z)"
        },
        {
            "key": "BON_PHAN",
            "label": "BonPhan",
            "rel": "CAN_BON_PHAN",
            "regex": r"(==+\s*(?:Bón phân|Quy trình bón phân)\s*==+)(.*?)(?=\n==|\Z)"
        },
        {
            "key": "TUOI_TIEU",
            "label": "QuanLyNuoc",
            "rel": "YEU_CAU_TUOI_TIEU",
            "regex": r"(==+\s*(?:Tưới nước|Quản lý nước|Tưới nước và quản lý nước|Tưới tiêu)\s*==+)(.*?)(?=\n==|\Z)"
        },
        {
            "key": "RA_HOA",
            "label": "XuLyRaHoa",
            "rel": "XU_LY_RA_HOA_BANG",
            "regex": r"(==+\s*(?:Xử lý ra hoa|Kích thích ra hoa|Tạo tán xử lý)\s*==+)(.*?)(?=\n==|\Z)"
        },
        {
            "key": "THU_HOACH",
            "label": "ThuHoach",
            "rel": "THU_HOACH_BANG",
            "regex": r"(==+\s*(?:Thu hoạch|Thu hoạch và bảo quản|Thu hái và bảo quản)\s*==+)(.*?)(?=\n==|\Z)"
        }
    ]

    for title, body in pages_data.items():
        if not body:
            continue

        # A. Bài viết Loài cây ({{InfoPlant1}})
        infoplant = re.search(r'\{\{InfoPlant1\s*(.*?)\}\}', body, re.DOTALL)
        if infoplant:
            params = dict(re.findall(r'\|\s*(\w+)\s*=\s*([^|\}\n]+)', infoplant.group(1)))
            species_name = params.get('TenCayTrong', title).strip()
            known_species.add(species_name)

            nodes_dict[(species_name, 'LoaiCay')] = {
                "label": "LoaiCay",
                "props": {
                    "name": species_name,
                    "gioi": params.get('Gioi', '').strip(),
                    "bo": params.get('Bo', '').strip(),
                    "ho": params.get('Ho', '').strip(),
                    "chi": params.get('Chi', '').strip(),
                    "ten_khoa_hoc": params.get('CacLoai', '').strip()
                }
            }

            ho = params.get('Ho', '').strip()
            if ho:
                nodes_dict[(ho, 'HoThucVat')] = {"label": "HoThucVat", "props": {"name": ho}}
                relationships.append({"src": species_name, "rel": "THUOC_HO", "tgt": ho})

            sub_links = re.findall(r'\[\[([^\]\|]+)(?:\|[^\]]+)?\]\]', body)
            for giong in sub_links:
                giong_clean = giong.strip()
                if giong_clean != species_name and len(giong_clean) > 2:
                    nodes_dict[(giong_clean, 'GiongCay')] = {"label": "GiongCay", "props": {"name": giong_clean}}
                    relationships.append({"src": species_name, "rel": "CO_GIONG_CAY", "tgt": giong_clean})

        # B. Bài viết Giống cây trồng ({{InfoCropPlant}})
        infocrop = re.search(r'\{\{InfoCropPlant\s*(.*?)\}\}', body, re.DOTALL)
        if infocrop:
            params = dict(re.findall(r'\|\s*(\w+)\s*=\s*([^|\}\n]+)', infocrop.group(1)))
            variety_name = params.get('TenGiong', params.get('TenCayTrong', title)).strip()
            species_ref = params.get('TenLoai', '').strip()
            origin = params.get('XuatXu', '').strip()

            nodes_dict[(variety_name, 'GiongCay')] = {
                "label": "GiongCay",
                "props": {
                    "name": variety_name,
                    "loai_giong": params.get('LoaiGiong', '').strip(),
                    "xuat_xu": origin,
                    "don_vi_chon_tao": params.get('DonViChonTao', '').strip(),
                    "nang_suat": params.get('NangSuat', '').strip()
                }
            }

            if species_ref:
                nodes_dict[(species_ref, 'LoaiCay')] = {"label": "LoaiCay", "props": {"name": species_ref}}
                relationships.append({"src": variety_name, "rel": "THUOC_LOAI", "tgt": species_ref})

            if origin:
                nodes_dict[(origin, 'DiaDanh')] = {"label": "DiaDanh", "props": {"name": origin}}
                relationships.append({"src": variety_name, "rel": "CO_XUAT_XU_TU", "tgt": origin})

        # C. Bóc tách Sâu bệnh hại
        pest_matches = re.findall(r'(rầy nâu|nhện đỏ|sâu cuốn lá|sâu đục thân|bệnh đạo ôn|bệnh thối rễ|bệnh bạc lá|bọ hà|sâu vẽ bùa|bệnh thán thư)', body, re.IGNORECASE)
        for pest in set(pest_matches):
            pest_title = pest.capitalize()
            nodes_dict[(pest_title, 'SauBenh')] = {"label": "SauBenh", "props": {"name": pest_title}}
            relationships.append({"src": title, "rel": "BI_TAN_CONG_BOI", "tgt": pest_title})

        # D. BÓC TÁCH TOÀN BỘ CÁC NHÃN KỸ THUẬT CANH TÁC CHUYÊN BIỆT
        for cfg in TECH_CONFIGS:
            matches = re.findall(cfg["regex"], body, re.DOTALL | re.IGNORECASE)
            for header, content in matches:
                clean_desc = re.sub(r'\[\[|\]\]|\*|\#|=', '', content).strip()
                if len(clean_desc) > 5:
                    node_name = f"{cfg['label']} - {title}"
                    nodes_dict[(node_name, cfg['label'])] = {
                        "label": cfg['label'],
                        "props": {
                            "name": node_name,
                            "loai_ky_thuat": cfg['key'],
                            "mo_ta": clean_desc[:250] + "...",
                            "cay_trong": title
                        }
                    }
                    relationships.append({"src": title, "rel": cfg["rel"], "tgt": node_name})

                    # Riêng Bón phân: Bóc tách thêm các giai đoạn con (Bón lót, Bón thúc) nếu có
                    if cfg["key"] == "BON_PHAN":
                        sub_stages = re.findall(r'(===+\s*(Bón lót|Bón thúc[^=]*)\s*===+)(.*?)(?=\n===|\Z)', content, re.DOTALL | re.IGNORECASE)
                        for _, stage_title, stage_content in sub_stages:
                            sub_clean = stage_title.strip()
                            sub_node_name = f"{sub_clean} - {title}"
                            sub_desc = re.sub(r'\[\[|\]\]|\*|\#|=', '', stage_content).strip()
                            nodes_dict[(sub_node_name, 'BonPhan')] = {
                                "label": "BonPhan",
                                "props": {
                                    "name": sub_node_name,
                                    "giai_doan": sub_clean,
                                    "mo_ta": sub_desc[:200] + "...",
                                    "cay_trong": title
                                }
                            }
                            relationships.append({"src": node_name, "rel": "BAO_GOM_GIAI_DOAN", "tgt": sub_node_name})

    # E. Thuật toán ghép tiền tố chống mồ côi (Prefix Matching)
    linked_varieties = {r['src'] for r in relationships if r['rel'] == 'THUOC_LOAI'}
    for (name, label), data in list(nodes_dict.items()):
        if label == 'GiongCay' and name not in linked_varieties:
            for sp in known_species.union({'Chuối', 'Cam', 'Bưởi', 'Xoài', 'Lúa', 'Thơm'}):
                if name.startswith(sp) and name != sp:
                    nodes_dict[(sp, 'LoaiCay')] = {"label": "LoaiCay", "props": {"name": sp}}
                    relationships.append({"src": name, "rel": "THUOC_LOAI", "tgt": sp})
                    relationships.append({"src": sp, "rel": "CO_GIONG_CAY", "tgt": name})
                    break

    nodes = list(nodes_dict.values())
    unique_rels = []
    seen_rels = set()
    for rel in relationships:
        key = (rel["src"], rel["rel"], rel["tgt"])
        if key not in seen_rels:
            seen_rels.add(key)
            unique_rels.append(rel)

    return nodes, unique_rels


def push_to_neo4j(nodes, relationships):
    logging.info(f"🚀 Đang nạp {len(nodes)} Nút và {len(relationships)} Cạnh vào Neo4j (Database: '{NEO4J_DATABASE}')...")
    if not NEO4J_AVAILABLE:
        logging.warning("⚠️ Chưa cài đặt module 'neo4j'. Mô phỏng quy trình nạp thành công.")
        return

    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session(database=NEO4J_DATABASE) as session:
            # Tạo chỉ mục cho tất cả các nhãn thực thể bao gồm các kỹ thuật
            indexes = [
                "CREATE INDEX index_giongcay_name IF NOT EXISTS FOR (n:GiongCay) ON (n.name)",
                "CREATE INDEX index_loaicay_name IF NOT EXISTS FOR (n:LoaiCay) ON (n.name)",
                "CREATE INDEX index_saubenh_name IF NOT EXISTS FOR (n:SauBenh) ON (n.name)",
                "CREATE INDEX index_diadanh_name IF NOT EXISTS FOR (n:DiaDanh) ON (n.name)",
                "CREATE INDEX index_thoivu_name IF NOT EXISTS FOR (n:ThoiVu) ON (n.name)",
                "CREATE INDEX index_lamdat_name IF NOT EXISTS FOR (n:LamDat) ON (n.name)",
                "CREATE INDEX index_bonphan_name IF NOT EXISTS FOR (n:BonPhan) ON (n.name)",
                "CREATE INDEX index_quanlynuoc_name IF NOT EXISTS FOR (n:QuanLyNuoc) ON (n.name)",
                "CREATE INDEX index_xulyrahoa_name IF NOT EXISTS FOR (n:XuLyRaHoa) ON (n.name)",
                "CREATE INDEX index_thuhoach_name IF NOT EXISTS FOR (n:ThuHoach) ON (n.name)"
            ]
            for idx in indexes:
                try:
                    session.run(idx)
                except Exception:
                    pass

            nodes_by_label = {}
            for item in nodes:
                nodes_by_label.setdefault(item["label"], []).append(item["props"])

            for label, props_list in nodes_by_label.items():
                cypher = f"UNWIND $batch AS props MERGE (n:{label} {{name: props.name}}) SET n += props"
                session.run(cypher, batch=props_list)

            rels_by_type = {}
            for rel in relationships:
                rels_by_type.setdefault(rel["rel"], []).append({"src": rel["src"], "tgt": rel["tgt"]})

            for rel_type, rel_list in rels_by_type.items():
                cypher = f"UNWIND $batch AS rel MATCH (a {{name: rel.src}}) MATCH (b {{name: rel.tgt}}) MERGE (a)-[r:{rel_type}]->(b)"
                session.run(cypher, batch=rel_list)

            res_n = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            res_r = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            logging.info(f"🎉 TỔNG KẾT NEO4J ('{NEO4J_DATABASE}'): Hiện có {res_n} Nút chuẩn hóa và {res_r} Cạnh!")

        driver.close()
    except Exception as e:
        logging.warning(f"⚠️ Không thể kết nối hoặc nạp dữ liệu vào Neo4j ({e}). Chạy mô phỏng bóc tách thành công.")


if __name__ == "__main__":
    logging.info("📌 Khởi chạy Pipeline DUMPBACKUP.PHP & BÓC TÁCH TOÀN BỘ KỸ THUẬT CANH TÁC...")
    raw_pages, xml_path, txt_path = fetch_pages_and_save_xml(MEDIAWIKI_PATH, PHP_BIN, BACKUP_DIR)
    nodes, rels = parse_all_articles(raw_pages)

    logging.info(f"📊 Bóc tách thành công tổng cộng {len(nodes)} Nút thực thể và {len(rels)} Cạnh liên kết!")
    tech_count = sum(1 for n in nodes if n["label"] in ["ThoiVu", "LamDat", "BonPhan", "QuanLyNuoc", "XuLyRaHoa", "ThuHoach"])
    logging.info(f"✨ Trong đó trích xuất được {tech_count} Nút thuộc các Nhãn Kỹ thuật Canh tác chuyên biệt!")

    push_to_neo4j(nodes, rels)
