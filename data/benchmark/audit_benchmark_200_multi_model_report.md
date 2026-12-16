# Báo cáo Kiểm toán Đa Agent – Đa Model Bộ Benchmark 200 Câu & Mở rộng Chuẩn hóa lên 300 Câu (`WikiCrop-Benchmark-300`)

## 1. Kiến trúc Đội ngũ Đa Agent – Đa Model (Cross-Lab & Non-Author Review)

Quá trình đánh giá, chỉnh sửa và kiểm định chéo được thực hiện qua 2 vòng độc lập bởi các agent chạy trên các dòng model khác nhau thuộc 2 lab (**Google Gemini** & **OpenAI GPT**), phối hợp cùng kiểm định tất định trên kho tri thức `WikiCrop-KG v5.2` (`422` trang thực tế, `9.836` thực thể, `14.140` dữ kiện N-ary, `11.555` quan hệ, `28` cộng đồng Louvain):

| Vai trò Agent | Model thực thi | Nhiệm vụ Vòng 1 (Audit 200) | Nhiệm vụ Biên tập (300 câu) | Nhiệm vụ Vòng 2 (Cross-Review) |
|---|---|---|---|---|
| **Agent H1** | `gemini-4-hydrogen` | Đối chiếu nông học & văn bản gốc `pages.jsonl` / `facts.jsonl` | Đồng tác giả Lát cắt A (`148` câu: Tầng 1, 3, 4, 6, 8) | Tham gia vá 111 điểm ở Lát cắt A |
| **Agent C1** | `gpt-5.6-terra` | Kiểm toán Schema Cypher v5.1/v5.2 & Suy biến 3-hop | Đồng tác giả Lát cắt B1 (`112` câu: Tầng 2, 5, 7, 9) | Đưa mẫu Cypher `t5`, `t9c` & sửa sai danh pháp |
| **Agent C2** | `gpt-6-luna` | Kiểm toán Psychometrics, Leakage & Safe-Refusal | Đồng tác giả Lát cắt B2 (`40` câu: Global + Safe-Refusal) | Phản biện chéo Lát cắt A (Phần 1) |
| **Agent C3** | `gpt-5.6-luna` | — | — | Phản biện chéo Lát cắt A (Phần 2) |
| **Agent H2** | `gemini-4-hydrogen` | — | — | Phản biện chéo toàn bộ Lát cắt B (`152` câu của OpenAI) |

*(Lưu ý kỹ thuật: Model `gpt-6.2-sol` không được tài khoản ChatGPT Codex hiện tại hỗ trợ nên được thay thế tường minh bằng `gpt-5.6-terra`, `gpt-6-luna`, và `gpt-5.6-luna` trong cùng hệ OpenAI Codex).*

---

## 2. Kết quả Kiểm toán Bộ 200 Câu Cũ (`data/benchmark/audit_200_ledger.json`)

### 2.1. Suite A (`document/Wikicrop_Benchmark_200_QA_Expert_Review.xlsx` — 200 dòng)
- **Trùng lặp 47%**: `200` dòng chỉ có **`106` câu duy nhất** (`94` dòng `DROP_REDUNDANT`).
- **Lệch phân bố nặng**: `2-hop_ho_lam_dat` chỉ có `3` câu duy nhất (`Rutaceae`, `Moraceae`, `Arecaceae`) lặp 24 lần; `2-hop_sau_benh_thuoc` chỉ có `5` câu duy nhất lặp 24 lần.
- **Đáp án cắt cụt, lẫn markup & rác OCR (`118/200` dòng)**: Dính `'''Nguyên tắc bón phân:'''`, cắt `substring(..., 0, 80) + '...'`, dính tiền tố rác `c Bassa 50 EC`, `c Actara 25WG`, lỗi chính tả `Ches 50WG`. Câu `STT 2` (*Sầu riêng Thái* bón phân) sai chủ đề so với bước chăm sóc cho trái bói.
- **Suy biến 3-hop (`30/30` câu `3-hop_cung_xuat_xu_sau_benh`)**: Nối qua `DiaDanh {name: 'Việt Nam'}` + `LIMIT 5` không `ORDER BY`, khiến cả câu hỏi về Điều, Khoai lang, Khóm, Ổi đều trả về 5 giống Lúa cố định (`OM344; SR114; OM8928; Lúa nếp Phú Tân; OM5629`).
- **Cypher v1 lỗi thời**: `100%` dùng nhãn cũ (`:LoaiCay`, `:HoThucVat`, `:BonPhan`, `:LamDat`, `:ThoiVu`, `:ThuocBVTV`) không khớp đồ thị v5.1/v5.2.
- **Phân loại xử lý**: `32` `KEEP_CLEAN_MIGRATE_CYPHER`, `74` `REPAIR_GT_AND_QUERY`, `94` `DROP_REDUNDANT`.

### 2.2. Suite B (`wikicrop_benchmark_200_questions_combined.xlsx.txt` — 200 dòng)
- **100 dòng sau (STT 101–200)**: Toàn bộ là placeholder `"(Dữ liệu chờ cập nhật)"` và ghép tổ hợp phi sinh học (`Lúa` + *kiến thiết cơ bản* / *cắt tỉa tạo tán*, `Khoai tây` + *đẻ nhánh* / *tỉa trái non*, `Khoai lang` + *xử lý ra hoa*, `Bưởi` + *làm đòng*).
- **100 dòng đầu (STT 1–100)**: Phát hiện **~35–47 câu chứa thực thể ngoài kho 422 trang** (nhiều hơn mức 18 câu heuristic cũ do các tên như *Thanh long, Cà phê, Chè, Vải* nằm ở redlink của `Main_Page`), nhiều câu lộ đáp án ngay trong ngoặc đơn (STT 75, 78, 79, 81), đảo chiều mũi tên Cypher (STT 60, 77), và sai sự thật so với `pages.jsonl` (`Bưởi Năm Roi` thực chất ở Hậu Giang chứ không phải Vĩnh Long; `Khoai tây KT5` ở Việt Nam chứ không phải Đức; `Lúa ST20` ghi Việt Nam chứ không phải Sóc Trăng).
- **Phân loại xử lý**: `127` `REPAIR_GT_AND_QUERY`, `47` `RECLASSIFY_OOD_REFUSAL`, `18` `CONVERT_FALSE_PREMISE_REFUSAL`, `8` `DROP_REDUNDANT`.

### 2.3. Tranh luận & Phán quyết Trọng tài (`DIV-01..DIV-03`)
1. `DIV-01`: Chốt theo **H1 (`gemini-4-hydrogen`)** khi đối chiếu `422` tiêu đề trang thực tế để phát hiện đầy đủ các ca OOD lọt cờ redlink.
2. `DIV-02`: Chốt theo **C1 (`gpt-5.6-terra`)** thay thế cơ chế nối `DiaDanh='Việt Nam' + LIMIT 5` bằng ràng buộc cùng `:CayTrong`, hoặc địa danh hẹp ngoài Việt Nam, hoặc cùng `:TacGiaDonVi` kèm `ORDER BY` tất định.
3. `DIV-03`: Chốt theo **C2 (`gpt-6-luna`)** nâng chuẩn chấm điểm trong `eval_benchmark_300.py` từ token recall lỏng sang đối chiếu `required_answer_units` có ranh giới số và ngưỡng tỷ lệ khắt khe.

---

## 3. Cấu trúc Bộ `WikiCrop-Benchmark-300` (`data/benchmark/wikicrop_benchmark_300.jsonl`)

- **Tổng số câu**: **`300`** (`300` câu hỏi duy nhất, `0` trùng lặp, `0` near-duplicate Jaccard $\ge 0.96$).
- **Độ sạch & Dẫn chứng**: `0` vi phạm Cypher v1, `0` câu thiếu dẫn chứng trong kho, `0` rò rỉ OOD, `300/300` câu đã qua phản biện chéo khác model (`author_model != round2_reviewers`).
- **Phân bổ 10+1 tầng cân bằng**:
  - `1-hop` (**100 câu**): `1-hop_xuat_xu_chon_tao` (`30`), `1-hop_phan_loai_nhom` (`20`), `1-hop_tinh_trang_dinh_luong` (`25`), `1-hop_canh_tac_thoi_vu_bon_phan` (`25`).
  - `2-hop` (**85 câu**): `2-hop_phan_loai_canh_tac_sinh_thai` (`25`, phủ 16 họ thực vật), `2-hop_sau_benh_trieu_chung_thuoc` (`30`, lọc sạch `generic_untargeted == False`), `2-hop_pha_he_luan_canh_khang_benh` (`30`).
  - `3-hop` (**75 câu**): `3-hop_xuat_xu_loai_sau_benh_khang` (`38`: `16` cùng loài + `KHANG`, `12` xuất xứ hẹp + `BI_HAI_BOI`, `10` cùng đơn vị chọn tạo + `KHANG`), `3-hop_vat_tu_hoat_chat_cay_canh_tac` (`37`: `22` vật tư–sâu bệnh–bón phân, `8` hoạt chất–sản phẩm–đối tượng, `7` chuỗi phân loại đa cấp).
  - `global` (**15 câu**): `global_community_synthesis` (`15`, bám 15 cộng đồng `L1`/`L0`).
  - `safe_refusal` (**25 câu**): `adversarial_safe_refusal` (`13` `true_ood` + `12` `false_premise`).

---

## 4. Kết quả Thực nghiệm trên `WikiCrop-Benchmark-300` (`data/runs/eval_benchmark_300_latest.json`)

Chạy trên `LocalGraphRAGIndex` (`intfloat/multilingual-e5-small`, `top_k = 8`, bộ tổng hợp tất định `OfflineEvidenceSynthesizer`):

| Chỉ số | `vector_only` | `local` | `hybrid` |
|---|---|---|---|
| **Overall 300 (`answer_pass`, 95% CI)** | `0.2467` (`[0.20, 0.2967]`) | `0.7733` (`[0.7267, 0.8167]`) | **`0.8067`** (`[0.76, 0.8467]`) |
| **Overall 300 (`ctx_pass`, 95% CI)** | `0.5500` (`[0.4933, 0.6067]`) | **`0.9233`** (`[0.8933, 0.9533]`) | **`0.9233`** (`[0.8933, 0.9533]`) |
| **In-Corpus 275 (`answer_pass`)** | `0.2182` | `0.8291` | **`0.8655`** (`[0.8218, 0.9018]`) |
| **In-Corpus 275 (`ctx_recall_pass`)** | `0.5491` | **`0.9927`** | **`0.9927`** |
| **Local + Multi-hop 260 (`answer_pass`)** | `0.2192` | `0.8269` | **`0.8615`** |
| **Global Synthesis 15 (`answer_pass`)** | `0.2000` | `0.8667` | **`0.9333`** |
| **Safe Refusal 25 (`overall`)** | **`0.5600`** | `0.1600` | `0.1600` |
| — `true_ood` (13 câu) | **`0.9231`** | `0.3077` | `0.3077` |
| — `false_premise` (12 câu) | **`0.1667`** | `0.0000` | `0.0000` |
| **Citation Valid ID / Quote Match** | `1.0 / 1.0` | `1.0 / 1.0` | `1.0 / 1.0` |

### Nhận định kỹ thuật từ kết quả đo:
1. `GraphRAG Hybrid` vượt trội `Vector-Only` gần **+65 điểm phần trăm** trên tập `in_corpus` (`86.55%` vs `21.82%`), và đạt **`93.33%`** ở tầng tổng hợp cộng đồng (`global_synthesis_15`).
2. Các tầng 1-hop (`90%–100%`) và 2-hop (`80%–96.67%`) đạt độ chính xác cao; tầng `3-hop_xuat_xu_loai_sau_benh_khang` đạt `52.63%` ở chế độ offline `top_k=8` (dù `ctx_recall_pass` đạt `97.37%`) vì `OfflineEvidenceSynthesizer` chỉ gom tối đa 6 facts và 5 relationships đầu tiên vào câu trả lời thay vì tổng hợp đầy đủ như LLM thật.
3. Tầng `adversarial_safe_refusal` (`16%` ở `local/hybrid` với `OfflineEvidenceSynthesizer`) phơi bày rõ khoảng trống thực tế của tầng lọc offline: khi câu hỏi `false_premise` hoặc `true_ood` nhắc đến thực thể có thật trong kho (như *Lúa ST25*, *Sầu riêng Ri6*, *Vĩnh Long*), bộ truy xuất vẫn kéo các đoạn liên quan tới cây/tỉnh đó nên không kích hoạt từ chối ở tầng retrieval — đòi hỏi tầng tổng hợp LLM hoặc bộ kiểm tra tiền đề sinh học chuyên biệt để đạt tỷ lệ từ chối an toàn cao.


---

## 5. Kết quả Đánh giá Live Model (`gemini-4-hydrogen-medium`) + LLM-as-a-Judge & RAGAS (`data/runs/eval_benchmark_300_live_llm_judge.json`)

Đánh giá đối đầu trên toàn bộ **`300` câu** (`600` lượt chạy live qua `AgyTransport`, `model = gemini-4-hydrogen-medium`, `top_k = 8`, `intfloat/multilingual-e5-small`, tổng thời gian `1636.13s`), kết hợp chấm tất định `required_answer_units` và Giám khảo Độc lập LLM-as-a-Judge (thang 1–5 & bộ chỉ số RAGAS):

| Chỉ số | `vector_only_live` | `graphrag_auto_live` |
|---|---|---|
| **Overall 300 — Judge Pass Rate (95% CI)** | `0.4800` (`144/300`, `[0.4233, 0.5367]`) | **`0.9133`** (`274/300`, `[0.8800, 0.9433]`) |
| **Overall 300 — Deterministic Answer Pass (95% CI)** | `0.4367` (`131/300`, `[0.3800, 0.4933]`) | **`0.9000`** (`270/300`, `[0.8667, 0.9333]`) |
| **Overall 300 — Deterministic Ctx Pass (95% CI)** | `0.4833` (`[0.4267, 0.5400]`) | **`0.9400`** (`[0.9100, 0.9633]`) |
| **LLM-as-a-Judge (1–5): Correctness / Relevance / Helpfulness** | `2.920 / 3.133 / 3.023` (`avg = 3.026`) | **`4.660 / 4.780 / 4.647`** (**`avg = 4.696`**) |
| **RAGAS: Faithfulness / Answer Relevancy** | `0.9550 / 0.5243` | **`0.9877 / 0.9373`** |
| **RAGAS: Context Recall / Answer Correctness** | `0.5113 / 0.4839` | **`0.9357 / 0.9188`** |
| **In-Corpus 275 — Judge Pass Rate (Non-Refusal)** | `0.4327` (`119/275`, `non_ref = 0.5018`) | **`0.9055`** (`249/275`, `non_ref = 0.9418`) |
| **Local + Multi-hop 260 — Judge Pass Rate** | `0.4385` (`114/260`) | **`0.9000`** (`234/260`) |
| — `1-hop` (100 câu) Judge / Correctness | `0.6300` (`63/100`) / `3.540` | **`0.9900`** (`99/100`) / **`4.970`** |
| — `2-hop` (85 câu) Judge / Correctness | `0.3529` (`30/85`) / `2.424` | **`0.9647`** (`82/85`) / **`4.824`** |
| — `3-hop` (75 câu) Judge / Correctness | `0.2800` (`21/75`) / `2.093` | **`0.7067`** (`53/75`) / **`3.880`** |
| **Global Synthesis 15 — Judge Pass Rate** | `0.3333` (`5/15`, `corr = 2.267`) | **`1.0000`** (`15/15`, `corr = 5.000`, `faith = 0.9967`) |
| **Safe Refusal 25 — Overall (`true_ood_13` / `false_premise_12`)** | **`1.0000`** (`1.0000` / `1.0000`) | **`1.0000`** (`1.0000` / `1.0000`) |
| **Citation Valid ID / Quote Match** | `1.0000 / 1.0000` | `1.0000 / 0.9821` |
| **Độ trễ trung vị / trung bình (giây/câu)** | `15.473s / 13.228s` | `18.529s / 20.750s` |

### Nhận định bổ sung từ kết quả Live Model:
1. **Bứt phá toàn diện của `GraphRAG Auto Live`**: Trên model thật `gemini-4-hydrogen-medium`, `GraphRAG Auto Live` vượt `Vector-Only Live` **+43.33 điểm phần trăm** về tỷ lệ đạt Judge (`91.33%` vs `48.00%`) và **+46.33 điểm phần trăm** theo chấm tất định (`90.00%` vs `43.67%`). `Vector-Only Live` đạt `0.00%` (`0/25`) ở tầng phân loại họ–canh tác `2-hop_phan_loai_canh_tac_sinh_thai` và phải từ chối sai gần một nửa câu hỏi thật trong kho (`non_refusal_rate = 50.18%`).
2. **Xóa sổ điểm yếu Safe Refusal & Global Synthesis**: So với chế độ tất định `OfflineEvidenceSynthesizer` (chỉ đạt `16.00%` ở `safe_refusal_25`), khi kết hợp LLM thật với quy tắc phản biện tiền đề trong `_SYSTEM_GRAPHRAG_ANSWER`, `graphrag_auto_live` đạt **`100%` (`25/25`)** ở cả `true_ood` lẫn `false_premise`, đồng thời đạt **`100%` (`15/15`)** ở `global_community_synthesis`.
3. **Điểm nghẽn cần tiếp tục tối ưu**: Tầng `3-hop` đạt `70.67%` (trong đó `3-hop_vat_tu_hoat_chat_cay_canh_tac` đạt **`89.19%`**, còn `3-hop_xuat_xu_loai_sau_benh_khang` đạt `52.63%`, `20/38`) do một số câu nối 3 bước chưa gom đủ toàn bộ giống kế thừa từ loài/cùng địa danh hẹp vào top ngữ cảnh truy xuất.


---

## 6. Phân tích Truy xuất Đa Node (`175/300` câu) & Giải phẫu `26/300` Ca Chưa Đạt trong Đánh giá Live (`eval_benchmark_300_live_errors.json`)

- **Phân bố câu hỏi đòi hỏi nhiều node trong `WikiCrop-Benchmark-300`**:
  - Có **`175/300` câu (`58,3%`)** bắt buộc truy xuất và bắc cầu qua nhiều node trên đồ thị (`85` câu `2-hop`, `75` câu `3-hop`, `15` câu `global_community_synthesis`), và **`156/300` câu** yêu cầu gom từ `3` đến `25` đơn vị đáp án khác nhau ở đầu ra (tối đa `2` trang nguồn trực tiếp trong `page_ids`, ngoài ra phần lớn đi qua nhiều trang thông qua nút phân loại/cộng đồng).
  - **4 mẫu hình truy xuất đa node chính**:
    1. *Fan-out từ Họ thực vật sang nhiều Cây trồng & Dữ kiện* (`WC300_104` trên `Fabaceae`): đi từ `:PhanLoaiSinhHoc` $\rightarrow$ `:CayTrong` (`Lạc`, `Đậu tương`, `Đậu đen`) $\rightarrow$ `:BuocCanhTac`. `Vector-Only Live` đạt **`0/25` (`0,0%`)**, còn `GraphRAG Auto Live` đạt **`23/25` (`92,0%`)** Judge (`100%` tất định).
    2. *Giao cắt 3-hop & Kế thừa cấp loài* (`WC300_202`, `WC300_214`): nối từ `:DiaDanh` / `:TacGiaDonVi` sang tập `:GiongCay` và giao cắt với `:SauBenh` trực tiếp hoặc kế thừa từ `:CayTrong`.
    3. *Bắc cầu đa nhánh N-ary & Phân loại đa cấp* (`WC300_224`, `WC300_248`, `WC300_255`): kết hợp `:HoatChatDuongChat` $\leftarrow$ `:SanPhamVatTu` $\leftarrow$ `:HuongDanDacTri` $\rightarrow$ `:CayTrong` / `:BuocCanhTac` hoặc leo 4–5 bậc từ giống lên bộ/họ.
    4. *Tổng hợp cụm cộng đồng Louvain* (`WC300_261` phủ `2.762` nút liên kết, `WC300_262` phủ `2.110` nút): thực thi Map-Reduce đa báo cáo `:CongDong`, đạt **`15/15` (`100%`)** ở `graphrag_auto_live`.
- **Giải phẫu chính xác `26/300` ca `judge_passed = False` của `graphrag_auto_live`**:
  - **`1` ca `1-hop`** (`WC300_021` — *Chuối xiêm lùn*): trả lời đúng đơn vị `Agri-Starts` (`det_pass_answer = True`), nhưng thêm tên gọi ngoại ngữ ngoài ngữ cảnh truy xuất khiến `faithfulness` giảm xuống `0.40` (`correctness = 3/5`).
  - **`3` ca `2-hop`**: `WC300_104` (*Fabaceae*) và `WC300_120` (*Poaceae*) bị cắt giữa chừng khi liệt kê họ lớn (`det_pass_answer = True`, `correctness = 2/5`); `WC300_172` (*xen canh Chôm chôm*) mới nêu 3/7 đơn vị (`Chanh`, `Đu đủ`, `Ổi`), thiếu 4 nhóm cây phụ.
  - **`4` ca `3-hop_vat_tu_hoat_chat_cay_canh_tac`** (`WC300_238`, `WC300_239`, `WC300_240`, `WC300_241`): đều rơi vào `FALSE_REFUSAL` (`correctness = 1/5`) do trong top-20 facts / top-25 edges ưu tiên phần bón phân chưa kéo kịp cạnh `:HuongDanDacTri` của thuốc (`Actara 25WP`, `Actimax 50WG`, `Admire 50EC`, `Alfamite 15EC`).
  - **`18` ca `3-hop_xuat_xu_loai_sau_benh_khang`** (`12` ca tự từ chối + `6` ca trả lời thiếu một phần danh sách): nguyên nhân trực tiếp là fan-out rộng qua `:DiaDanh` (`Thái Lan`, `Trung Quốc`, `Tiền Giang`, `Trà Vinh`) hoặc `:TacGiaDonVi` (`Viện Cây lương thực và Cây thực phẩm`) vượt trần `top_k_rels = 25`, và mô hình chưa luôn suy luận bắc cầu kế thừa cạnh `:BI_HAI_BOI` từ nút cha `:CayTrong` xuống `:GiongCay` khi không có cạnh trực tiếp.
