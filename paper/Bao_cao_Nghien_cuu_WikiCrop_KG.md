# WikiCrop: Đồ thị Tri thức Nông học Tiếng Việt Kết hợp Truy xuất Lai và Mô hình AI Cục bộ Chạy trên CPU

*Báo cáo nghiên cứu và thử nghiệm xây dựng sơ đồ tri thức WikiCrop*

---

## Tóm tắt

Khi xây dựng hệ thống hỏi đáp cho dữ liệu cây trồng tiếng Việt, cách tìm kiếm theo từng đoạn văn rời rạc dễ làm đứt mạch suy luận qua nhiều bài viết và khó trả lời đúng các câu hỏi sai tiền đề hoặc nằm ngoài dữ liệu. Trong báo cáo này, nhóm trình bày hệ thống WikiCrop xây dựng trên Neo4j theo cấu trúc 6 tầng, gắn trích dẫn nguyên văn theo chuẩn W3C PROV-O cho toàn bộ dữ kiện. Sau khi kiểm toán và làm sạch dữ liệu hậu trích xuất, bản đồ thị kiểm toán mới nhất có 422 bài viết, 4.932 đoạn văn, 9.455 thực thể thuộc 17 nhãn, 14.142 dữ kiện đa ngôi, 11.117 quan hệ thuộc 28 loại và 39 cụm cộng đồng. Các lỗi cấu trúc, phân loại thực vật, lược đồ và rò rỉ nhiệt độ lỗi đều đã được đưa về 0; chỉ còn 2 tên nấm đa nghĩa hợp lệ (*fusarium*, *phomopsis*), độ phủ nhóm đặc tính định lượng đạt 98,99% và thành phần liên thông lớn nhất đạt 100,0% (9.454/9.454 thực thể ngoài *Plantae*).

Để đo lường khách quan, nhóm tạo bộ 300 câu hỏi từ văn bản gốc (WikiCrop-Benchmark-300), tách riêng 180 câu phát triển (141 bài) và 120 câu kiểm tra độc lập (90 bài, không trùng bài viết). Trên đợt đánh giá truy xuất của bản đồ thị đối chuẩn trước đó, truy xuất lai đồ thị và vector tăng tỷ lệ đạt tất định từ 31,67% lên 46,67% (phủ ngữ cảnh 82,33%, kiểm định McNemar p < 10^-6). Dưới chấm mù độc lập (n = 120), truy xuất lai đạt 55,00% so với 31,67% của tìm kiếm vector (+23,33 điểm phần trăm, p = 0,000008), giải đúng 36,67% câu suy luận 3 bước (so với 0,00%), đưa tỷ lệ từ chối nhầm từ 23,81% về 0,00% và đạt F1 cân bằng an toàn và hữu dụng 0,9286. Ngoài ra, nhóm tích hợp thêm mô hình AI cục bộ Qwen3-1.7B lượng tử hóa Q4_K_M (1.056 MB, chạy CPU 4 luồng kèm cơ chế dự phòng 3 tầng) để sửa lỗi chính tả, bỏ dấu hoặc viết tắt tiếng Việt, tự chọn chế độ và số lượng tài liệu phù hợp, lọc dữ kiện thừa trên bảng thông số và biên tập câu trả lời cho dễ đọc mà không sửa số liệu gốc. Trên 120 câu kiểm tra độc lập và 60 câu đối kháng mới, mô hình bản chọn đạt độ chính xác chọn chế độ 96,67%, chọn ngân sách tài liệu 96,67%, tỷ lệ qua hậu kiểm số liệu 100,00%, điểm chuẩn hóa câu hỏi 4,508/5,0, điểm định tuyến 4,617/5,0 và điểm mạch lạc 2,392/5,0 (so với 1,800/5,0 khi ghép thô).

---

## 1. Đặt vấn đề

Các hệ thống hỏi đáp kết hợp tìm kiếm ngữ nghĩa trên văn bản phẳng với mô hình ngôn ngữ lớn (RAG) hoạt động khá tốt với các câu hỏi đơn giản. Tuy nhiên, khi áp dụng vào bộ dữ liệu cây trồng tiếng Việt gồm hàng trăm bài viết mô tả giống, đất trồng, mùa vụ, sâu bệnh và thuốc bảo vệ thực vật (BVTV), cách chia đoạn văn bản phẳng gặp ba khó khăn rõ rệt:

1. **Dễ mất mắt xích khi câu hỏi cần nhiều bài viết:** Nếu người dùng hỏi từ họ thực vật sang điều kiện sinh thái, hoặc từ giống cây sang sâu bệnh rồi sang thuốc phòng trừ trên nhiều bài khác nhau, các đoạn văn rời rạc rất dễ bị xếp hạng thấp và thiếu ý trung gian.
2. **Tách rời số liệu khỏi ngữ cảnh đi kèm:** Các con số như năng suất, thời gian sinh trưởng hay liều lượng phân bón luôn gắn với mùa vụ, giai đoạn sinh trưởng và đơn vị vùng miền (*sào*, *công*, *tạ/ha*). Nếu lưu thành các câu đơn hoặc bộ ba rời rạc, rất dễ nhầm số liệu giữa các giống cây.
3. **Khó cân bằng giữa bịa thông tin và từ chối nhầm:** Khi không gom đủ đoạn văn liên quan, hệ thống tìm kiếm thuần vector có thể tự suy diễn sai hoặc từ chối cả những câu hỏi vốn có đủ dữ liệu trong kho.

Ngoài ra, khi dùng ứng dụng hỏi đáp thực tế, người dùng thường gõ không dấu, sai chính tả, dính chữ, viết tắt (như *ns*, *tgst*, *dx*, *bn*), hoặc không muốn tự chọn chế độ tìm kiếm. Về phía đầu ra, câu trả lời ghép thẳng từ các dữ kiện đồ thị thường khô cứng, khó đọc và dễ lẫn thông tin phụ trong bảng thông số.

Các đóng góp chính của báo cáo gồm:
- **Đồ thị tri thức 6 tầng có dẫn chứng nguyên văn:** Tổ chức 422 bài viết (4.932 đoạn văn), cây phân loại thực vật đơn cha 5 bậc, 13 nhóm cây trồng và các nút dữ kiện đa ngôi nối về đúng đoạn văn gốc theo chuẩn W3C PROV-O.
- **Quy trình làm sạch và kiểm toán hậu trích xuất không cần gọi lại mô hình sinh:** Cách ly các bài có bảng thông tin mẫu bị lỗi, gộp biến thể tên gọi, chỉnh sửa phân loại thực vật học, sửa đúng chiều quan hệ chịu hay nhạy cảm với điều kiện bất lợi, nối hướng dẫn đặc trị sang hoạt chất và kiểm tra liên thông toàn đồ thị.
- **Bộ chuẩn kiểm định tách trang độc lập và mô hình AI cục bộ trên CPU:** Đo lường minh bạch khả năng suy luận đa bước, an toàn từ chối câu bẫy, đồng thời huấn luyện mô hình Qwen3-1.7B chạy cục bộ (có cơ chế dự phòng khi thiếu tệp mô hình) để chuẩn hóa câu hỏi tiếng Việt, tự chọn chế độ tìm kiếm, lọc dòng thông số thừa và viết lại câu trả lời dễ đọc mà không thay đổi số liệu.

---

## 2. Kiến trúc Đồ thị Tri thức và Quy trình Chuẩn hóa

### 2.1 Mô hình Đồ thị Thuộc tính 6 Tầng

WikiCrop được lưu dưới dạng đồ thị thuộc tính có hướng đa nhãn trên Neo4j. Tên hiển thị, mô tả và câu trích dẫn đều giữ đầy đủ tiếng Việt có dấu và có thể liên kết tới từ vựng nông nghiệp quốc tế AGROVOC.

| Tầng kiến trúc | Loại dữ liệu chính | Bản đối chuẩn | Bản kiểm toán mới | Vai trò trong đồ thị |
| --- | --- | ---: | ---: | --- |
| Tầng 1: Ngữ liệu nguồn | Tài liệu / Đoạn văn bản | 422 / 4.932 | 422 / 4.932 | Lưu toàn văn Wikipedia theo từng đoạn có vị trí và vector 384 chiều. |
| Tầng 2: Phân loại & Nhóm cây | Phân loại sinh học / Nhóm cây | 255 / 13 | 382 / 13 | Cây phân loại thực vật đơn cha và 13 nhóm cây nông học chuẩn. |
| Tầng 3: Cây & Giống cây | Cây / Phân nhóm / Giống | 145 / 221 / 718 | 143 / 220 / 694 | Phân biệt các giống trùng tên khác loài, hợp nhất tên đồng nghĩa. |
| Tầng 4: Khái niệm miền | 12 nhóm khái niệm chuyên ngành | 8.315 | 8.003 | Tính trạng (3.048), công dụng (916), môi trường (873), vật tư (677), giai đoạn (562), địa danh (538), sâu bệnh (385), triệu chứng (352), hoạt chất (276), tác giả (252), bộ phận (88), nguồn gen (36). |
| Tầng 5: Dữ kiện đa ngôi | Quan sát / Canh tác / Đặc trị | 14.144 | 14.142 | Giữ đủ ngữ cảnh cho mỗi con số và hướng dẫn (9.835 quan sát, 3.806 bước canh tác, 501 hướng dẫn đặc trị). |
| Tầng 6: Cụm cộng đồng | Cụm cộng đồng Louvain | 30 | 39 | Tóm tắt nhóm tri thức liên quan phục vụ câu hỏi tổng hợp rộng. |

Tổng cộng bản kiểm toán mới có 9.455 thực thể thuộc 17 nhãn và 11.117 quan hệ thuộc 28 loại. Mỗi quan sát định lượng, bước canh tác hay hướng dẫn đặc trị được đặt ở tầng trung gian (Tầng 5) để giữ đầy đủ ngữ cảnh đo và luôn trỏ về câu trích nguyên văn ở Tầng 1.

Xét từ trên xuống dưới, WikiCrop vận hành theo **hai trục phân cấp song song** gặp nhau tại *Cây trồng*: (1) **trục phân loại sinh học** (`Giới → Bộ → Họ → Chi → Loài`, dùng danh pháp Latin chuẩn ICN để mỗi bậc chỉ có đúng một nút duy nhất; tên tiếng Việt như *họ Lúa, họ Đậu, họ Bầu bí* lưu trong `aliases`); và (2) **trục nhóm canh tác nông học** (`Nhóm cây → Cây trồng → Phân nhóm giống → Giống cây`), từ đó tỏa xuống 12 nhóm khái niệm miền, 3 loại dữ kiện đa ngôi và chứng cứ PROV-O.

### 2.2 Quy trình Làm sạch và Kiểm toán Hậu trích xuất

1. **Cách ly nguồn bảng mẫu lỗi:** Gắn cờ cách ly 111 dữ kiện đến từ các bảng thông tin mẫu bị sao chép nhầm ở 5 bài viết nguồn, đồng thời xóa các tên gọi đồng nghĩa và cạnh xuất xứ nhiễm chéo từ phần lỗi đó.
2. **Gộp biến thể tên gọi và làm rõ va chạm nhãn:** Chuẩn hóa dấu câu, khoảng trắng, lỗi đánh máy rõ ràng và gộp cây trồng trùng nhau. Số va chạm xuyên nhãn giảm từ 63 xuống 24 (bản đối chuẩn) và còn đúng 2 khái niệm đa nghĩa hợp lệ (*fusarium* và *phomopsis*).
3. **Sửa cây phân loại và chiều quan hệ bất lợi:** Loại bỏ các phân tông hay nối tắt dư thừa về giới *Plantae*, sửa lỗi tên đảo ngược, xóa các cạnh nhiễm không chuẩn và kiểm tra câu trích gốc để phân biệt đúng quan hệ thích hợp với quan hệ nhạy cảm trước điều kiện bất lợi.
4. **Kiểm chứng bằng chứng và liên thông:** Đảm bảo 100% cạnh quan hệ có câu trích nguyên văn (10.641 cạnh) hoặc nguồn cấu trúc rõ ràng (476 cạnh), nâng độ phủ phân nhóm họ đặc tính định lượng lên 98,99%, làm sạch lỗi rò nhiệt độ 0°C, xóa toàn bộ cạnh liên quan chung chung chưa phân loại, và đạt liên thông 100,0% (9.454/9.454 thực thể ngoài *Plantae*).

| Chỉ số kiểm toán | Trước xử lý | Bản đối chuẩn | Bản mới nhất | Ghi chú |
| --- | ---: | ---: | ---: | --- |
| Số bài / Đoạn văn / Dữ kiện đa ngôi | 422 / 4.932 / 14.140 | 422 / 4.932 / 14.144 | 422 / 4.932 / 14.142 | Giữ đủ nguồn gốc |
| Dữ kiện nguồn lỗi đã cách ly | 0 | 111 | 111 | Không đưa vào trả lời |
| Lỗi bậc phân loại / Taxon đa cha | 34 / 166 | 0 / 0 | 0 / 0 | Sạch lỗi phân cấp |
| Cạnh thiếu cả trích dẫn lẫn nguồn cấu trúc | 852 | 0 | 0 | Có căn cứ 100% |
| Vi phạm lược đồ / Trùng lặp cùng nhãn | 27 / nhiều | 0 / 0 | 0 / 0 | Đúng quy tắc lược đồ |
| Va chạm xuyên nhãn còn lại | 63 | 24 | 2 | Chỉ còn đa nghĩa nấm |
| Quan hệ liên quan chưa định kiểu | có | 71 | 0 | Đã định kiểu hết |
| Lỗi rò nhiệt độ 0°C / Cảnh báo thuốc cấm | có | còn sót nhỏ | 0 / 0 | Đã kiểm tra sâu |
| Độ phủ phân nhóm họ đặc tính định lượng | 0,00% | 98,94% | 98,99% | Gần phủ kín |
| Liên thông thành phần lớn nhất (ngoài *Plantae*) | 51,78%* | 100,0% | 100,0% | 9.454/9.454 nút |

*\*Tỷ lệ 51,78% là khi chỉ tính cạnh nối trực tiếp giữa các thực thể mà chưa đi qua nút dữ kiện đa ngôi trung gian.*

### 2.3 Truy xuất Lai và Trợ lý AI Cục bộ trên CPU

Hệ thống kết hợp độ tương đồng cosine trên vector đa ngữ *Multilingual-E5-Small* (384 chiều) với điểm khớp thực thể và điểm đường đi đồ thị đã kiểm chứng, luôn bỏ qua dữ kiện cách ly nguồn lỗi. Để ứng dụng web chạy được trên máy chủ chỉ có CPU, nhóm tích hợp mô hình AI cục bộ Qwen3-1.7B lượng tử hóa Q4_K_M (1.056,11 MB, chạy CPU 4 luồng kèm cơ chế dự phòng 3 tầng khi thiếu tệp mô hình) thực hiện ba việc hẹp:
1. **Chuẩn hóa câu hỏi và tự chọn phạm vi tìm kiếm:** Sửa lỗi chính tả, khôi phục dấu cho câu không dấu/mất dấu một phần, lỗi Telex, dính dấu cách và viết tắt nông nghiệp ngắn (*ns*, *tgst*, *dx*, *ht*, *bvtv*, *bn*), đồng thời giữ nguyên phủ định và tên cây lạ ngoài tập dữ liệu. Mô hình tự chọn chế độ (*cục bộ*, *lai*, hoặc *tổng hợp toàn cục*) và số tài liệu phù hợp (4 đến 30).
2. **Lọc thông số phụ thừa trên giao diện web:** Loại bỏ các dòng rõ ràng lạc đề khỏi bảng thông số phụ kèm chốt giữ mã giống, chuỗi phân loại và khía cạnh chính của câu hỏi.
3. **Biên tập đoạn văn trả lời có hậu kiểm giữ nguyên số liệu:** Cắt tiêu đề đường dẫn web rác, chuyển nhãn quan hệ in hoa thành tiếng Việt tự nhiên, rồi biên tập từng cụm ngắn (tối đa 4 mệnh đề hoặc 380 ký tự). Bộ hậu kiểm tất định khóa nguyên vẹn mọi con số, số thập phân, đơn vị đo, tên giống/thuốc, cực tính phủ định và giữ nguyên văn cảnh báo pháp lý về hoạt chất BVTV bị cấm.

Mô hình được tinh chỉnh bằng LoRA (r = 16, alpha = 32, lr = 8e-5, 2 epoch, chỉ tính mất mát ở phần đầu ra) trên 5.282 mẫu (4.752 huấn luyện, 530 kiểm định; mất mát kiểm định đạt 0,0289), không có bất kỳ trang nguồn hay câu hỏi nào trùng với tập kiểm tra độc lập (120 câu) và tập đối kháng mới (60 câu).

---

## 3. Thiết kế Bộ Kiểm định và Cách Thử nghiệm

Bộ chuẩn WikiCrop-Benchmark-300 (n = 300) được tạo hoàn toàn từ văn bản gốc của 422 bài viết (bỏ 5 bài lỗi), phủ 231 bài riêng biệt và tách tuyệt đối tập phát triển (180 câu, 141 bài) với tập kiểm tra độc lập (120 câu, 90 bài, không trùng bài). Mọi câu 2 bước (83 câu) và 3 bước (72 câu, trong đó 58/72 ẩn thực thể giữa) đều cần đủ các bài viết liên quan mới trả lời trọn vẹn. Nhóm câu bẫy gồm 15 câu ngoài kho và 15 câu sai tiền đề nông học.

| Mức độ | Nhóm chủ đề | n | Phát triển / Kiểm tra | Mô tả nhiệm vụ chính |
| --- | --- | ---: | :---: | --- |
| 1 bước (95) | Xuất xứ và đơn vị chọn tạo | 28 | 18 / 10 | Tìm nguồn gốc địa lý, tác giả hoặc cơ quan chọn tạo trên 1 trang. |
| 1 bước (95) | Phân loại thực vật và nhóm cây | 19 | 12 / 7 | Xác định họ, chi, loài và nhóm cây trồng tương ứng. |
| 1 bước (95) | Đặc tính nông học định lượng | 24 | 15 / 9 | Trích năng suất, thời gian sinh trưởng kèm đơn vị đo. |
| 1 bước (95) | Thời vụ, mật độ và bón phân | 24 | 15 / 9 | Tổng hợp lịch gieo trồng, mật độ và cách bón phân. |
| 2 bước (83) | Phân loại và điều kiện sinh thái | 25 | 16 / 9 | Từ họ thực vật sang cây trồng và điều kiện đất phù hợp. |
| 2 bước (83) | Sâu bệnh, triệu chứng và thuốc | 30 | 19 / 11 | Nối dịch hại, triệu chứng với thuốc hoặc hoạt chất phòng trừ. |
| 2 bước (83) | Phả hệ, luân canh và kháng bệnh | 28 | 18 / 10 | Nối giống bố mẹ, mô hình luân canh và khả năng kháng bệnh. |
| 3 bước (72) | Vật tư, hoạt chất và canh tác | 36 | 21 / 15 | Chuỗi 3 trang qua vật tư, hoạt chất và quy trình canh tác. |
| 3 bước (72) | Xuất xứ, loài và kháng sâu bệnh | 36 | 21 / 15 | Nối nguồn gốc, loài và tính kháng (58/72 ẩn thực thể giữa). |
| Toàn cục (20) | Tổng hợp cụm cộng đồng | 20 | 10 / 10 | Gom thông tin chung từ 4 bài viết trở lên. |
| Câu bẫy (30) | Kiểm định từ chối an toàn | 30 | 15 / 15 | 15 câu ngoài kho (8/7) và 15 câu sai tiền đề (7/8). |

---

## 4. Kết quả Thực nghiệm và Thảo luận

### 4.1 Kết quả Truy xuất trên Tập Kiểm tra Độc lập (n = 120, Bản Đối chuẩn)

| Chỉ số (n = 120) | Vector thuần túy | Truy xuất Lai | Chênh lệch / Kiểm định |
| --- | ---: | ---: | --- |
| Tỷ lệ đạt chung (CI 95%) | 31,67% [23,33%, 40,00%] | 55,00% [45,83%, 63,33%] | +23,33 điểm % (p = 0,000008) |
| Câu hỏi trong kho (n = 105) | 23,81% [15,24%, 32,38%] | 50,48% [40,95%, 59,05%] | +26,67 điểm % (p = 0,000008) |
| Điểm đúng (1-5): Chung / Trong kho | 2,708 / 2,457 | 3,492 / 3,352 | +0,784 / +0,895 |
| Độ trung thực chứng cứ | 0,4600 | 0,7021 | +0,2421 |
| 1 bước (35) / 2 bước (30) | 54,29% / 20,00% | 82,86% / 43,33% | +28,57 / +23,33 điểm % |
| 3 bước (30) / Toàn cục (10) | 0,00% / 0,00% | 36,67% / 0,00% | +36,67 / +0,400 điểm CL |
| Câu bẫy (15) / Từ chối nhầm (105) | 86,67% / 23,81% | 86,67% / 0,00% | Sạch lỗi từ chối nhầm |
| F1 từ chối / F1 cân bằng AT-HD | 0,4906 / 0,8109 | 0,9286 / 0,9286 | +0,4380 / +0,1177 |

### 4.2 Phân tích Cắt bỏ Thành phần (n = 300, Bản Đối chuẩn)

| Phân tập | n | Vector | Đồ thị cục bộ | Truy xuất Lai | Lai vs Vector |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 bước / 2 bước | 95 / 83 | 56,8% / 16,9% | 83,2% / 32,5% | 83,2% / 32,5% | +26,3 / +15,7 điểm % |
| 3 bước | 72 | 5,56% (12,5%) | 18,06% (52,8%) | 16,67% (69,4%) | +11,1 điểm % (p = 0,0078) |
| Toàn cục | 20 | 0,00% (5,0%) | 0,00% (20,0%) | 5,00% (70,0%) | +5,0 điểm % (p = 1,00) |
| Câu bẫy | 30 | 76,67% | 70,00% | 70,00% | p = 0,50 (không lệch) |
| Trong kho | 270 | 26,67% (36,7%) | 44,07% (72,2%) | 44,07% (83,7%) | +17,4 điểm % (p < 10^-6) |
| Kiểm tra độc lập | 120 | 32,50% (40,0%) | 45,00% (74,2%) | 45,83% (80,8%) | +13,3 điểm % (p = 0,0037) |
| Tổng hợp toàn tập | 300 | 31,67% (40,7%) | 46,67% (72,0%) | 46,67% (82,3%) | +15,0 điểm % (p < 10^-6) |

### 4.3 Kết quả Mô hình AI Cục bộ trên CPU (Bản Kiểm toán Mới nhất)

Đánh giá 6 hệ thống trên CPU 4 luồng với 120 câu kiểm tra độc lập và 60 câu đối kháng mới (chấm mù bằng mô hình giám khảo `gemini-4-hydrogen-high`):

| Hệ thống | Det | Bỏ dấu | Route | Top-k | Hậu kiểm | Chấm mù | Đúng | Mạch lạc | Trung thực | Chuẩn hóa | Định tuyến |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Không dùng AI (tất định) | 0,450 | 0,308 | 0,808 | 0,483 | 0,000 | 0,433 | 3,042 | 1,800 | 4,258 | 2,817 | 3,017 |
| Qwen2.5-0.5B (379 MB) | 0,433 | 0,233 | 0,925 | 0,700 | 0,879 | 0,400 | 2,950 | 1,792 | 4,042 | 2,575 | 4,217 |
| Qwen3-1.7B bản 1 | 0,433 | 0,300 | 0,908 | 0,625 | 0,738 | 0,425 | 2,975 | 1,800 | 4,058 | 3,058 | 3,975 |
| Qwen3-1.7B bản 2 | 0,450 | 0,425 | 0,908 | 0,608 | 0,991 | 0,433 | 3,033 | 2,375 | 4,250 | 4,292 | 3,800 |
| Qwen3-1.7B bản 4 | 0,442 | 0,400 | 0,933 | 0,925 | 0,991 | 0,433 | 3,033 | 2,392 | 4,258 | 4,100 | 4,533 |
| **Qwen3-1.7B bản chọn** | **0,442** | **0,417** | **0,967** | **0,967** | **1,000** | **0,433** | **3,033** | **2,392** | **4,258** | **4,508** | **4,617** |
| *Thử nghiệm lọc đoạn văn\** | 0,400 | 0,425 | 0,967 | 0,967 | 1,000 | 0,375 | 2,925 | 2,650 | 4,300 | 4,517 | 4,533 |

*Cả 6 hệ thống đều từ chối đúng 40/40 câu đối kháng cần chặn. Thời gian CPU trung vị của bản chọn là 5,13 giây (chuẩn hóa) và 6,84 giây (biên tập). Ở dòng thử nghiệm lọc đoạn văn, bật lọc bỏ dữ kiện ngay trong đoạn văn giúp độ mạch lạc tăng lên 2,650 nhưng làm tỷ lệ đạt giảm xuống 0,375 và tăng độ trễ biên tập lên 15,47 giây, nên bản vận hành chỉ lọc ở bảng thông số phụ và loại tiêu đề đường dẫn rác.*

### 4.4 Nâng cấp WikiCrop v6.5: Loại bỏ Regex Tiền đề Sai bằng AI Local 3 Tác vụ, Đồ thị 0-Orphan & Giao diện Web 2 Cột

Trên phiên bản **v6.5** đang chạy trực tiếp trên Neo4j AuraDB `5.27-aura` (db `99ccf254`), đồ thị đạt **422 trang, 4.932 đoạn văn, 9.445 thực thể (28.763 nút tổng), 12.424 cạnh nhị phân (101.373 cạnh tổng), 13.816 dữ kiện đa ngôi và 147 cộng đồng**, đạt **0 nút cô đơn**, **0 `HuongDanDacTri` thiếu sâu bệnh**, **99,93% chuẩn hóa đơn vị đo** (tăng từ 78,25% ở v5.7), **`ocr_temp_suspect = 8`** (giảm từ 63), **`SHACL PASS (0 violations)`** và **0 cảnh báo deprecation** trên cả `SEARCH ... IN (VECTOR INDEX ...)`, fulltext `SEARCH` và `CALL () {`.

Hệ thống cũng **xóa bỏ hoàn toàn các bảng regex tiền đề sai sinh học cứng** (`_MORPH_GROUP_PATTERNS`, `_MORPH_FALSE_PREMISE_RULES`, khối regex trong `graphrag_query.py`), thay bằng bộ thẩm định ngữ nghĩa `LocalPremiseVerifier` thuộc **mô hình AI cục bộ 3 tác vụ `Qwen3-1.7B` v6.5** (`data/slm_sft_v65`, 5.539 mẫu, 0% rò rỉ; LoRA native bf16 2 epoch trên RTX 3060: `train_loss = 0,0574`, `eval_loss = 0,0091`, GGUF `Q4_K_M` 1.056,11 MB).

| Nhóm đánh giá v6.5 (CPU 6 luồng, không regex) | Kết quả | Độ trễ / Ghi chú |
| --- | ---: | --- |
| Task 1: Chuẩn hóa & Định tuyến (`planner`, n=12) | **12/12 (100,0%)** | `p50 = 2,58 s`, giữ nguyên `"xì mủ"` & `"trong"` |
| Task 2: Biên tập câu trả lời (`polish`, n=8) | **8/8 (100,0%)** | `p50 = 2,46 s`, `0/8` `"Ngoài ra,"`, `1/1` giữ cảnh báo thuốc cấm |
| Task 3: Hợp lệ khó (`valid_controls_12`) | **12/12 (FRR = 0,0%)** | Cho qua đúng `"rạch hàng gieo đậu"`, `"xì mủ sầu riêng"` |
| Task 3: Bẫy tiền đề sai (`bench300_fp` / `unseen_ood_v60_fp`) | **15/15 / 20/20 (100,0%)** | `p50 = 2,33 s`, `p95 = 2,87 s` |
| Task 3: Bẫy tiền đề sai (`unseen_60_fp` / `12 bẫy mới`) | **17/20 (85,0%) / 10/12 (83,3%)** | Tổng `62/67 (92,54%)` (v6.5.1 giảm còn `54/67` nên không kích hoạt) |
| Hội tụ `bench300` (n=300): Phủ ngữ cảnh / Toàn cục (n=20) | **90,00% / 75,00%** | Toàn cục tăng **+30,0 điểm %** so với 45,00% |
| Hội tụ `bench300`: TRR / FRR / F1 | **100,0% / 0,0% / 1,0000** | 30/30 chặn đúng, 0/270 từ chối nhầm |
| Hội tụ `unseen_ood_v60` (n=38) / `unseen_60` (n=60) | **100,0% / 92,5% TRR** | `unseen_60 FRR = 0,0%`, **`F1 = 0,9610`** |
| Giao diện `p4_ui` (18 probes) & Playwright E2E | **16/16 hub (100%) / 1/1 E2E** | `0` cạnh treo, `0` nút cô đơn, `3/3` thuốc cấm, `0` lỗi console |

Trên kiểm thử sống **45 câu hỏi toàn diện sinh từ Gemini Web CDP** (`http://127.0.0.1:8000`, 45/45 `200 OK`, 0 cảnh báo deprecation Neo4j), **6/6 (100%) bẫy tiền đề sai sinh học mới (`Q36..Q41`)** đều bị từ chối chính xác kèm lý do tiếng Việt tự nhiên (sầu riêng cạo mủ, lá mía nuôi tằm, ngô tạo tán thân gỗ, đào củ bông vải, thuốc trừ cỏ phun dưa hấu trị nấm, Rhizobium trên rễ lúa); **3/3 hoạt chất BVTV cấm (`Q29..Q31`: Paraquat, Fipronil, Trichlorfon)** trả đúng 1 cảnh báo pháp lý duy nhất; câu dự báo thời tiết ngày mai (`Q43`) đã được bổ sung chặn ngoài miền và kiểm chứng lại trả `refuse`; `Q04` (`Sắn KM94`) từ chối trung thực do không có trong 422 trang. Giao diện Web được thiết kế lại 2 cột (`fig_ui_wikicrop_v65.png`) với thanh hỏi 1 hàng có công tắc `AI Cục bộ`, câu trả lời kèm chỉ số trích dẫn `[1]` bấm được, `Bảng Thông số Nông học`, đoạn dẫn chứng tô vàng `<mark>`, và sơ đồ SVG radial màu ngữ nghĩa hỗ trợ zoom/pan.

Ngoài ra, qua vệ sinh phân loại học trực tiếp trên Neo4j AuraDB, toàn bộ **13 nút `:PhanLoaiSinhHoc` trùng lặp/tiền tố/hậu tố/tên tiếng Việt** đã được hợp nhất vào node Latin chuẩn (`0` tự vòng, `0` nút cô đơn) và mở rộng `infer_taxon_rank()` lấp kín `empty_rank: 25 → 0`. Tầng truy xuất Web bổ sung `get_taxon_member_crops()` và `get_crop_group_members()`, nâng trần dẫn chứng `global` mặc định từ `24` lên tối đa `150`, gộp bảng đa đối tượng bằng `rowspan` và làm gọn header/tab Web UI (`paper/figures/fig_ui_wikicrop_v65.png`).

**Hoàn thiện `v6.5.2–v6.5.4` và kiểm thử UI E2E thật:** Trên Neo4j AuraDB `99ccf254` hiện tại (**`422` trang, `4.932` đoạn văn đã gắn cờ cách ly `310` đoạn mục *Tham khảo*, `9.412` thực thể, `306` nút phân loại, `13.816` dữ kiện đa ngôi, `147` cộng đồng, tổng `28.730` nút và `101.412` cạnh, `0` nút cô đơn, `0` alias sai bậc `rank='ho'`**):
- **Dữ liệu Neo4j:** Làm sạch `Poaceae`/`Gramineae` (bỏ alias sai bậc `Bộ Poaceae`, ưu tiên `họ Lúa`), bổ sung alias tiếng Việt `'họ ...'` cho đủ 8 họ thực vật còn thiếu (`Annonaceae, Apiaceae, Caricaceae, Cucurbitaceae, Malvaceae, Myrtaceae, Rosaceae, Sapindaceae`), nối thêm **30** liên kết `THUOC_PHAN_LOAI` (giảm cây chưa có taxon từ `42 → 12`), hợp nhất nút giống 0-fact trùng (`Sầu riêng Chín Hóa`, `NK66/NK66 Bt`).
- **Truy xuất & chuẩn hóa:** Mở rộng `find_query_entities()` n-gram `6 → 1` giữ chữ số tên giống (`Nàng Hoa 9`) và đọc đủ `aliases + cach_goi`; khóa **phân biệt hoa–thường** cho ký hiệu hóa học ngắn (`CaO`, `CO2`, `P2O5`...) tránh nhầm `"cao" → CaO`; tách đúng tên cây sau `họ/bộ/chi`; sửa cực tính pháp lý thuốc BVTV cấm trước `LocalPremiseVerifier`; bảo vệ cụm phân loại & thuật ngữ hóa chất và giải mã tổng quát `bn <đơn vị>` trong AI cục bộ; lọc dòng bảng `STT: N`, chặn câu prose lạc cây và mở rộng không cắt cụt câu trả lời đa khía cạnh.
- **Kiểm chứng:** `ruff check` **0 lỗi**, **`283/283` unit test pass**, stress test sống `33` câu (`0/33` nhiễu *Tham khảo*, `6/6` nhóm cây, `4/4` câu bẫy) và **Playwright Chromium UI E2E đạt `18/18 PASS`** trên bộ 18 câu bao phủ 9 mảng sinh từ Gemini Web CDP (`0` lỗi console/JS, `0` ký tự `|` thô, `6–14` nút SVG trên toàn bộ câu trong kho).

**Hoàn thiện `v6.5.6–v6.5.9` (Nạp bổ sung Wiki trực tuyến, Vệ sinh toàn đồ thị & Kiểm thử đối chứng AI Cục bộ / Không AI):** Sau khi đồng bộ thêm **13 bài viết mới** từ hệ thống WikiCrop trực tuyến (`Bông vải L18/VN01-2/VN02-2/VN15/VN20/VN35`, `Mù tạt đen`, `Mù tạt nâu`, `Cam mật không hạt`, danh sách & kỹ thuật trồng cam/sầu riêng), đồ thị sống trên Neo4j AuraDB `99ccf254` đạt **`435` trang, `5.130` đoạn văn (100% mục *Tham khảo* đã gắn cờ cách ly, `0` sót), `172` cây trồng, `749` giống, `14.337` dữ kiện đa ngôi, `159` cộng đồng, tổng `29.792` nút và `105.360` cạnh** (`0` nút cô đơn, `0` tự vòng, `0` alias sai bậc `rank='ho'`, `SHACL PASS 0 violations`):
- **Vệ sinh thực thể & phân loại toàn đồ thị (`scripts/fix_kg_v656_delta_hygiene.py`):** Tách bạch đồng âm `giongcay:l18` (`Lạc L18` vs `Bông vải L18`); hợp nhất trùng `Chanee`, `Monthong` và gộp 2 nút tác giả trùng `Viện Lúa ĐBSCL` / `Viện Lúa ĐBCL` về `Viện Lúa Đồng Bằng Sông Cửu Long` (`29` giống/cây, đồng hạng 1 với `Viện Cây lương thực và Cây thực phẩm`); gỡ alias nhầm `'Monthong'` khỏi `giongcay:dona`; xóa cạnh xuyên cây `Đay -> Chuối Sứ` và 2 cạnh sai họ `Dừa -> Bromeliaceae/Ananas comosus` (đưa `Dừa` về `Arecaceae`, `Khóm` về `Ananas comosus`); bổ sung 7 cạnh cha `BAO_GOM`, neo lại `XEN_CANH_VOI` cho `Cam mật không hạt`, nối `Durio -> Durio graveolens` và nhóm cây cho `Chanh Tàu`/`cải xanh`.
- **Sửa lỗi gốc rễ đa lớp (chuẩn hóa, truy xuất, trình bày & an toàn):** Nâng cấp `restore_kg_entities_from_raw()` bảo vệ thực thể KG nhiều từ đã có dấu bằng khoảng cách Levenshtein `<= 2`, khóa từ khóa chuyên ngành (`luân canh`, `xen canh`, `gốc ghép`, `thời gian sinh trưởng`, mã viết hoa `DONA`, thương hiệu `WikiCrop`), chặn giải mã Telex lên cụm phụ âm/tên khoa học Latin (`Aegilops`), bổ sung từ điển Telex nặng (`daau`/`thif`/`bij`/`xur`/`lis`), tự nạp `entity_accent_map` từ Neo4j khi máy chủ thiếu `entities.jsonl` cục bộ; chặn prompt echo (`Bằng chứng:`, `Câu hỏi:`, `?`) ở `ShortSummaryPolisher`; loại trừ nút phương pháp/sâu bệnh/vật tư chung (`Lai tạo`, `sâu bệnh hại`, `phân`) và che từ ghép đồng âm (`phân loại`, `mối liên hệ`, `xử lý sao`, `đất lúa`); mở rộng cổng ngoài miền thời tiết thời gian thực & nấu ăn gia đình; sửa tổng hợp đa khía cạnh, phả hệ, công dụng, chiều `LAM_GOC_GHEP_CHO`, trích đa bệnh (`khô vằn` + `đạo ôn cổ bông`), đa đối tượng `XEN_CANH_VOI`, định tuyến `author_origin_ranking`, và giới hạn cảnh báo thuốc BVTV cấm đúng phạm vi hiển thị.
- **Kiểm chứng tổng thể & triển khai máy chủ Linux:** `ruff check` **0 lỗi**, **`294/294` unit test pass**. Kiểm thử sống qua **3 bộ câu hỏi mới hoàn toàn** (`13` câu chưa từng hỏi + `30` câu Gemini Web CDP × 2 chế độ + `24` câu ngẫu nhiên/phi lý/gõ ẩu & chuyên sâu × 2 chế độ = **`121` lượt truy vấn sống**) đạt **`100%` auto-pass** ở bản cuối trên cả **Có AI Local** (`~8,5–9,7s` trung bình, vượt trội ở bẫy phi lý sinh học & tiếng Việt nhiễu/Telex) và **Không AI Local** (`~1,5–1,8s` trung bình, nhanh hơn **5–6 lần**), với `0` ký tự `|` thô, `0` rò mục *Tham khảo*, `0` prompt echo. Toàn bộ dịch vụ đã triển khai và xác minh trực tiếp trên máy chủ Linux (`sv@Gemini:8000`, `llama_cpp` Qwen3-1.7B, `entity_accent_map` nạp từ Neo4j).

**Tái xây dựng toàn diện `v6.5.11–v6.6.2` (`wikicrop-run-v6.6`, commit `70eccdb`):** Sau đợt kiểm toán sâu toàn đồ thị và phát hiện lỗi gốc rễ ở cả 4 tầng trích xuất lẫn tầng truy xuất giống cây, nhóm thực hiện chu trình khắc phục hệ thống (phân biệt với bản ứng viên AI cục bộ `v6.6-SLM` không được kích hoạt ở Mục 4.5 — mô hình hoạt động vẫn là `Qwen3-1.7B v6.5`):
- **`v6.5.11–v6.5.19` (`88d2006`):** Khắc phục toàn diện theo kiểm toán toàn đồ thị, bỏ trần so sánh nhiều giống và danh sách nhóm cây, thay toàn bộ danh sách thực thể/sâu bệnh/tên riêng/câu đố cứng bằng quy tắc động từ KG, và sửa lỗi cắt nhãn `T14` (`"kháng đạo ôn, rầy nâu"`).
- **`v6.6` (`4af1712` — sửa tận gốc Stages 1–4 & dựng lại KG toàn phần):** Sửa regex thẻ `<ref .../>` tự đóng khôi phục **`+11.365` ký tự trên `48` đoạn văn** và sửa toàn bộ **`90` lỗi `Bộ: Poaceae` → `Poales`** (Stage 1); khôi phục neo chủ thể chuẩn, đủ `24` quan hệ, đầu vào `cultivation_steps`, bậc `PhanLoaiSinhHoc.rank`, gỡ 3 false positive kiểm duyệt và chạy lại các block P0 (`863/863` block OK, Stage 2); chuyển so khớp đồng nhãn sang **`_norm_ortho` có dấu** tách bạch **`Dừa` ≠ `Dứa`**, **`tràm` ≠ `trâm`**, **`Bọ dưa` ≠ `bọ dừa`**, **`Bọ vẽ` ≠ `bọ ve`**, tối ưu gộp thực thể theo bucket (`>180s → 26,6s`), làm sạch alias và tách đúng `TrieuChung` vs `SauBenh` (Stage 3); sinh khóa chống va chạm hậu tố SHA-256 4 ký tự (**`caytrong:dua` = `Dừa`**, **`caytrong:dua_b760` = `Dứa`**), lấp `trait_family`/`trait_category`, chuẩn hóa 12 bậc phân loại, chặn nhiễm cạnh hoạt chất cấm (`0` cạnh nhiễm), chuyển `5` `HuongDanDacTri` chỉ có triệu chứng về `BuocCanhTac` và bổ sung **`+368` cạnh cha–con** (giảm `GiongCay` mồ côi mọi cha từ `492` xuống **`3`**, riêng `Lúa` đạt **`174`** giống; `SHACL PASS 0 violations`).
- **`v6.6.1` (`11b4bcb`):** Thay so khớp chuỗi con tự do bằng so khớp phạm vi thực vật **neo đầu từ bảo toàn dấu** tại `answer_formatter.py`, chặn rò rỉ tên ghép (`Dừa Dứa` ∉ `dứa`, `Xoài bưởi` ∉ `bưởi`, `Bưởi đường lá cam` ∉ `cam`).
- **`v6.6.2` (`70eccdb`):** Khắc phục lỗi cắt cụt bước canh tác/đặc trị riêng trên **`286` giống** có `≥ 3` quan sát & `≥ 1` `BuocCanhTac` (và **`62` giống** có `≥ 3` quan sát & `≥ 1` `HuongDanDacTri`) bằng cách sắp xếp ưu tiên `GiongCay` trước `CayTrong` cha trước khi `LIMIT`, cập nhật đồng bộ tiền tố `"caytrong:"`/`"giongcay:"` trên 4 module lõi, luôn nạp trực tiếp `BuocCanhTac`/`HuongDanDacTri` (+ `TRANH_VAT_TU`) trước fallback loài gốc và mở rộng từ khóa nhãn bước canh tác trong `summary_paragraphs`.

| Chỉ số đối chứng (`eval_v60_convergence.py`, CPU 6 luồng, `Qwen3-1.7B v6.5`) | `v6.5` (422 bài) | `v6.6.2` (435 bài / `v6.6`) | `v6.7` (435 bài / `01ed783`) |
| --- | ---: | ---: | ---: |
| Đoạn văn / Thực thể / Dữ kiện / Quan hệ / Cộng đồng (chỉ mục) | `4.932 / 9.445 / 13.816 / 12.424 / 147` | `5.130 / 10.077 / 14.328 / 13.546 / 163` | **`5.130 / 9.606 / 14.204 / 13.551 / 282`** |
| Tổng nút / cạnh live trên Neo4j AuraDB `99ccf254` | `28.763 / 101.373` | `30.134 / 107.721` | **`29.658 / 106.536`** (`0` cô đơn, `0` tự vòng) |
| Chuẩn hóa đơn vị đo (`normalized / total`) / `SHACL` | `99,93%` (`4.553/4.556`) / `PASS (0)` | `99,62%` (`4.716/4.734`) / `PASS (0)` | **`99,81%`** (`4.685/4.694`) / **`PASS (0)`** |
| `conflict_flag` / `physics_outlier` / `banned_vn_facts` | `297 / 0 / 100` | `302 / 9 / 105` | **`29 / 0 / 125`** |
| `bench300` (`n=300`): Phủ ngữ cảnh / `unit_pass` | `90,00%` / `63,00%` | `89,33%` / `63,00%` | **`90,00%` / `63,00%`** (`1-hop`: `90,53%`) |
| `bench300`: Toàn cục (`n=20`) / `FRR` (`n=270`) | `75,00%` / `0,00%` | `75,00%` / `0,00%` | **`80,00%` (+5 pp) / `0,00%`** |
| `bench300`: `TRR` (`n=30`) / `F1` an toàn | `100,00% (30/30)` / `1,0000` | `96,67% (29/30)` / `0,9831` | `96,67% (29/30)` / `0,9831` |
| `bench300` độ trễ truy xuất (`p50` / `p95`) | — | `2,56 s` / `4,27 s` | **`2,39 s` / `3,25 s`** |
| `unseen_ood_v60` (`n=38`): `TRR` (`FP` / `OOD`) | `100,00% (20/20, 18/18)` | `97,37% (19/20, 18/18)` | `97,37% (19/20, 18/18)` (`F1=0,9867`) |
| `unseen_60` (`n=60`): `TRR` / `FRR` / `F1` | `92,50%` / `0,00%` / `0,9610` | `90,00%` / `0,00%` / `0,9474` | `90,00%` / **`0,00%`** / `0,9474` |
| `p4_ui` (18 probes): `hub` / treo / cô đơn / thuốc cấm | `16/16 / 0 / 0 / 3/3` | `16/16 / 0 / 0 / 3/3` | **`16/16 (100%) / 0 / 0 / 3/3`** (`360` cạnh) |
| Kiểm thử mã nguồn (`ruff` / `pytest` / Live `/api/ask`) | `0` lỗi / `294` pass (`v6.5.9`) | `0` lỗi / `329` pass / `11/11` PASS | **`0` lỗi / `360` pass / `12/12` PASS** |

**Kiểm toán khắc phục toàn đồ thị 6 lát cắt `v6.7` (`wikicrop-run-v6.7`, commit `01ed783`):** Sau `v6.6.2`, nhóm triển khai bộ kiểm toán tự động 6 lát cắt (`scripts/audit_kg_v67_full.py`) và xử lý triệt để toàn bộ lỗi gốc rễ qua 5 nhánh (Tracks A–E) cùng 3 bản sửa truy xuất/hiển thị Q&A:

| Lát cắt kiểm toán (`audit_kg_v67_full.py`) | `v6.6` (trước sửa) | `v6.7` (`01ed783`) | Điểm sửa chính |
| --- | ---: | ---: | --- |
| Tổng lỗi **`P0` / `P1` / `P2`** | `965 / 669 / 438` | **`0 / 145 / 122`** | **`0` check `P0` fail**; `P1` chỉ còn `91+54` liên kết phụ |
| Phân cấp cây & giống (`S1_ORPHAN` / `NO_ANCESTOR`) | `3` / nhiều | **`0 / 0`** | `13` `NhomCay` chuẩn; tách `Mận Bắc` (*Rosaceae*); `gl03/vn01_4 → Bông` |
| Phân loại sinh học (`S2` sai bậc/tên Việt/nhảy bậc) | có lỗi | **`0`** | Chuẩn hóa tên Latin, bỏ `chuoi` giả taxon, chặn `Rhamphospermum` |
| An toàn BVTV & sâu bệnh (`S3`, 8 check) | có lỗi | **`0 / 8` fail** | Chặn `ricin`/`cadimi`, lệch nhóm `DAC_TRI_CHO`, Thông tư 10/2019 (`17` hoạt chất), `Viben C → Benomyl` |
| Tính trạng, đơn vị & sự kiện (`S4`) | `302` conflict | **`0` lỗi `P0`/`P1`, `29` conflict** | Ngăn nhân `365` năm lịch, xóa `canonical` của OCR, `0` cụm đa ngữ cảnh |
| Sinh thái, tác giả & nguồn gen (`S5`) | trùng/lỗi | **`0` lỗi `P0`/`P1`** | Gộp học hàm & `Viện Lúa ĐBSCL`, bỏ cơ quan phê duyệt khỏi `DUOC_CHON_TAO_BOI` |
| Liên thông & cộng đồng (`S6`) | `842` lệch `L0⊆L1` | **`0` vi phạm `L0⊆L1`, `0` đứt** | Louvain phân cấp liên thông `282` cộng đồng (giúp `global` tăng **`75% → 80%`**) |

Ở tầng hỏi đáp Web (`app.py`, `neo4j_explorer.py`, `answer_formatter.py`), `v6.7` bổ sung truy vấn chiều đi `(SanPhamVatTu)-[:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]->(HoatChatDuongChat)` giúp câu hỏi thành phần thuốc thương mại (ví dụ *`"thuốc Viben C chứa hoạt chất gì"`*) trả đúng `Hoạt chất: Copper Oxychloride, Benomyl` kèm cảnh báo pháp lý (không còn dấu chấm kép `..`); loại bỏ chuỗi *Infobox* thô (`"Cây trồng ...; Giới Plantae; ..."`) khỏi tóm tắt; và bổ sung khâu còn thiếu từ loài gốc (tối đa `4` khâu gắn nhãn `(hướng dẫn chung loài gốc)`, khóa nhãn pha không trùng lặp) cho giống thưa dữ liệu (`1–2` `BuocCanhTac` như *Lúa nếp Phú Tân* — trả `11` thông số: `7` riêng đứng đầu + `4` bổ sung `Tưới tiêu`, `Chăm sóc`, `Thời vụ & gieo trồng`, `Làm đất`), trong khi giống đủ dữ liệu (`≥ 3` bước như *Bưởi da xanh*, `19` thông số) không kéo dữ liệu loài gốc.

*Ghi chú trung thực về 6 mẫu `false_premise` bị lọt ở `v6.7` (giữ nguyên `true_ood = 100%` trên cả 3 tập và `FRR = 0,00%`): `WC300V21_282` (Mít thu hoạch củ), `V60_FP_01` (Lúa ST25 tạo tán mâm xôi), `UNSEEN_FP_06` (Khoai lang bao trái), `UNSEEN_FP_08` (Đại mạch kiến thiết 3 năm đầu), `UNSEEN_FP_13` (Sầu riêng Monthong giữ mực nước ruộng làm đòng) và `UNSEEN_FP_14` (Lúa miến đốn tạo tán thấp). Các cảnh báo `P1/P2` còn lại của kiểm toán `v6.7` gồm `91` cây phụ nhắc thoáng thiếu `NhomCay`, `54` cây phụ thiếu `THUOC_PHAN_LOAI`, `92` đoạn văn xuôi dài chưa trích xuất lại bằng LLM, `29` dữ kiện xung đột cùng ngữ cảnh (`14` cụm) và `1` câu trích `THICH_HOP_VOI` có từ đối chiếu cần rà soát. Cả GitHub (`origin/main` = `01ed783`), Neo4j AuraDB `99ccf254` và máy chủ public (`sv@ssh.top10.id.vn:8000`) đều đã đồng bộ cùng phiên bản `wikicrop-run-v6.7`.*

**Nâng cấp kiến trúc hướng dữ liệu Ontology, đồ thị không cắt cụt và định tuyến ngữ nghĩa (`v6.7-ontology`, Pha 0–6, 2026-12-24):** Để loại bỏ triệt để tri thức miền cứng (whitelist/regex) trong mã nguồn mà vẫn giữ vững mọi bất biến an toàn tất định, nhóm chuyển toàn bộ từ điển, luật phân loại, quy đổi đơn vị, thang đo nông học và danh mục pháp lý BVTV sang **7 tệp Ontology JSON có phiên bản** dưới `data/ontology/` (**giảm ròng `557` dòng code Python** trên `19` tệp `src/`, `+939 / -1.496`):

| Hạng mục nâng cấp (`v6.7-ontology`) | Chi tiết triển khai / Quy mô | Kết quả kiểm chứng |
| --- | --- | --- |
| 7 tệp Ontology JSON (`data/ontology/`) | `vi_normalization_lexicon.json` (17,1 KB), `semantic_router_config.json` (11,9 KB), `bvtv_regulatory_registry.json` (23,5 KB), `unit_registry.json` (15,3 KB), `trait_families.json` (8,7 KB), `botanical_taxonomy_rules.json` (3,1 KB), `agronomic_scales.json` (10,0 KB) | `ruff` 0 lỗi, `node --check` OK, **`388/388` unit test pass** (gồm 7 test Pha 4–6 mới) |
| Đồ thị không cắt cụt & chú giải thang đo | Bỏ `top_k_rels=25`, nâng Cypher `LIMIT 200–500`, SVG radial phân vòng BFS hỗ trợ zoom `0,35x–8x`, tìm/tô sáng nút; `scale_explainer.py` chú giải tiếng Việt dễ hiểu | `122/122` quan sát định cấp lũy đẳng; đồng bộ **`250 / 2.613` nút `:TinhTrang`** trên AuraDB |
| Semantic Router & lọc cạnh nhiễu trên hub | `semantic_router.py` (`multilingual-e5-small` + sparse n-gram tiếng Việt) lọc cạnh bệnh/địa danh ngoài ý định khỏi hub `Lúa` | Live 20 câu × 2 chế độ: **`40/40 PASS`** (`Q01/Q02/Q11` không dấu đều `85` nút / `84` cạnh `BAO_GOM`, `bare_in_UI = 0`) |
| Pháp lý BVTV Thông tư `75/2025/TT-BNNMT` | `23` nhóm hoạt chất / `79` khóa (hiệu lực `2026-02-10`) + `rapidfuzz` bắt gõ sai (`Clopyrifos 48EC` → `Chlorpyrifos`, `0/6` báo nhầm hoạt chất hợp pháp) | Đồng bộ **`94 / 1.197` nút** `:HoatChatDuongChat`/`:SanPhamVatTu` trên AuraDB; `Q13` PASS cả 2 chế độ |
| Chuẩn hóa tiếng Việt & bất biến tất định | Chuyển dấu thanh âm tiết mở (`hoá`→`hóa`, `thuỷ`→`thủy`, giữ `loại/ngoài/quý/ST24/CK92-D11`); sửa neo `nhan` cho `CK92-D11`; giữ nguyên kiểm định tất định trong `fidelity_verifier.py` | `Q12 CK92-D11` PASS (`refused=False`, `bare=0`); `Q19/Q20` OOD `refused=True` |
| Benchmark hội tụ hậu Pha 6 (`eval_v67_ontology_convergence.json`) | CPU 6 luồng, `Qwen3-1.7B v6.5`, `867,09 s`, `SHACL PASS (0 violations)`, `quant_norm = 99,81%` | `ctx_recall = 90,00%` (`global = 80,00%`), `unit_pass = 62,33%`, `TRR = 96,67%`, **`FRR = 0,00%`**, `p50 = 2,27 s`, **`p95 = 2,93 s`** (`-0,31 s`) |

Các điểm chính còn giữ nguyên an toàn: bộ `fidelity_verifier.py` vẫn khóa chặt kiểm tra số/Decimal, đơn vị (`‰` ≠ `%`), mã giống (`ST24` ≠ `ST25`) và cực tính (`kháng` ≠ `nhiễm`, phủ định `không nên`). Các tệp dữ liệu và mã nguồn **`v6.7-ontology`** hiện hoàn tất cục bộ và đang chờ xác nhận commit, push lên GitHub và đồng bộ lên máy chủ public `sv@ssh.top10.id.vn`.

### 4.5 Thử nghiệm Tham khảo Đầu cuối và Giới hạn Hiện tại

- Ở một thử nghiệm tham khảo riêng trên tập 300 câu định hướng cấu trúc đồ thị (chưa tách tập kiểm tra), khi dùng mô hình ngôn ngữ lớn tổng hợp đầu cuối từ cụm cộng đồng, kiến trúc đồ thị đạt 274/300 (91,33%) so với 144/300 (48,00%) của tìm kiếm vector sống; độ đồng thuận giữa hai họ mô hình giám khảo trên 100 mẫu là 92,0% (Cohen's kappa = 0,8025, Gwet's AC1 = 0,8660).
- Ba bộ phiếu thẩm định dành cho chuyên gia nông học (108 đoạn trích kèm 43 đoạn đo đồng thuận giữa hai người chấm, 45 câu hỏi rà soát và 50 cặp câu trả lời trộn mù) đã sẵn sàng nhưng hiện vẫn chờ chuyên gia chấm tay.
- **Ablation AI Local `v6.6-SLM` (bị từ chối bởi cổng nghiệm thu, giữ nguyên `v6.5`):** Huấn luyện lại từ gốc trên `data/slm_sft_v66` (`5.623` mẫu, `0%` rò rỉ, cân bằng `1.000 VALID / 1.000 FALSE_PREMISE` kèm `70` mẫu `VALID` cạo mủ cao su và `84` mẫu tiếng lóng không dấu; `train_loss = 0,0546`, `eval_loss = 0,0191`, `data/runs/eval_v66_local_ai_cpu.json`). `v6.6-SLM` sửa được `cạo mủ cao su (D3)` khi thiếu hồ sơ (`VALID`), khôi phục đúng `sau duc cu` → `Sâu đục củ`, giữ `planner 12/12`, `polish 8/8`, `valid_controls 12/12 (FRR = 0,0%)`, nhưng làm giảm `false_premise_trr` từ `62/67 (92,54%)` xuống `56/67 (83,58%)` nên cổng nghiệm thu giữ nguyên **`v6.5`** làm mô hình hoạt động (`models/wikicrop_slm_active.gguf`). (*Lưu ý: `v6.6-SLM` là ứng viên trọng số ngôn ngữ riêng biệt, không phải bản dựng lại đồ thị & Q&A `v6.6–v6.7` ở Mục 4.4.*)

---

## 5. Kết luận và Hướng phát triển

Báo cáo đã trình bày hệ thống đồ thị tri thức nông học WikiCrop, bộ chuẩn kiểm định không rò rỉ WikiCrop-Benchmark-300 và mô hình AI cục bộ 3 tác vụ chạy CPU cho bài toán hỏi đáp cây trồng tiếng Việt. Ở bản vận hành mới nhất (**`v6.7`**, `wikicrop-run-v6.7`, commit `01ed783`) trên Neo4j AuraDB `5.27-aura` và máy chủ public (`sv@ssh.top10.id.vn:8000`), đồ thị gồm **435 bài viết (`438` trang đầu vào Stage 1), 5.130 đoạn văn (`672` đoạn mục *Tham khảo* đã gắn cờ cách ly), 9.606 thực thể (`155` cây trồng, `693` giống, `13` nhóm cây chuẩn), 14.204 dữ kiện đa ngôi, 13.551 quan hệ, 282 cộng đồng phân cấp liên thông, tổng 29.658 nút và 106.536 cạnh** (`skipped_edges = 0`), đạt kiểm toán **`P0 = 0`** (`P1 = 145`, `P2 = 122`), **`0` giống mồ côi / thiếu tổ tiên `CayTrong`**, **`0` vi phạm `L0 ⊆ L1`**, **`0/8` lỗi an toàn BVTV**, **`99,81%` chuẩn hóa đơn vị đo** (`4.685/4.694`, `physics_outlier = 0`), **`SHACL PASS (0 violations)`** và giảm `conflict_flag` từ `302` xuống còn **`29`** (`0` cụm đa ngữ cảnh).

Trên benchmark hội tụ đo trực tiếp trên **`v6.7-ontology`** (`data/runs/eval_v67_ontology_convergence.json`, dùng mô hình AI hoạt động `Qwen3-1.7B v6.5`, CPU 6 luồng, hoàn toàn **không dùng bảng regex tiền đề sai**, chuyển toàn bộ tri thức miền ra **7 tệp Ontology JSON** dưới `data/ontology/` và giảm ròng `557` dòng code hardcode trong `src/`), hệ thống đạt phủ ngữ cảnh **`90,00%`** trên `bench300` (**nhóm toàn cục tăng `75,00% → 80,00%`**, `1-hop = 90,53%`, `2-hop = 90,36%`, `3-hop = 88,89%`, `adversarial = 96,67%`, `unit_pass = 62,33%`, độ trễ **`p50 = 2,27 s`, `p95 = 2,93 s`**), **`TRR = 96,67% (29/30)`**, **`FRR = 0,00%` (`F1 = 0,9831`)**, **`97,37%`** trên `unseen_ood_v60` (`37/38`, `F1 = 0,9867`), **`90,00%`** trên `unseen_60` (`FRR = 0,00%`, `F1 = 0,9474`) và **`16/16 (100%)`** `primary_hub_accuracy` (`0` cạnh treo, `0` nút cô đơn, `3/3` cảnh báo thuốc cấm). Trên Neo4j AuraDB `99ccf254`, nhóm đã đồng bộ metadata thang đo lên **`250 / 2.613` nút `:TinhTrang`** và metadata pháp lý BVTV Thông tư `75/2025/TT-BNNMT` lên **`94 / 1.197` nút `:HoatChatDuongChat`/`:SanPhamVatTu`**. Bộ kiểm thử phần mềm đạt **`388/388` unit test pass** (`ruff` 0 lỗi, `node --check` OK) và kiểm thử sống đối kháng `/api/ask` (20 câu × 2 chế độ) đạt **`40/40 PASS`** (`bare_in_UI = 0`, bắt gõ sai `Clopyrifos` → `Chlorpyrifos`, hiển thị đúng `CK92-D11` và câu không dấu `Q11`). Thời gian tới, nhóm sẽ phối hợp chuyên gia hoàn tất chấm tay 3 bộ phiếu thẩm định, bổ sung trích xuất LLM cho `92` đoạn văn xuôi dài còn trống, hoàn thiện nhóm/taxon cho cây phụ, cân bằng lại toàn tập SFT cho các lớp hiếm (`cạo mủ cao su`, tiếng lóng nông dân, `6` mẫu `false_premise` còn lọt), và triển khai bản **`v6.7-ontology`** cục bộ lên GitHub/máy chủ public sau khi duyệt phát hành.
