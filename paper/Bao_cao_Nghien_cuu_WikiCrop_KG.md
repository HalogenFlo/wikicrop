# WikiCrop-KG: Kiến trúc Đồ thị Tri thức Đa tầng Có Truy vết Nguồn gốc và Truy xuất Kết hợp cho Bài toán Hỏi đáp Nông học Tiếng Việt

*Báo cáo Nghiên cứu Khoa học và Thực nghiệm Kỹ thuật Tri thức Nông nghiệp*

---

## Tóm tắt

Các hệ thống tạo sinh tăng cường truy xuất (RAG) dựa trên văn bản phẳng thường phá vỡ cấu trúc phân cấp sinh học, làm đứt mạch suy luận xuyên trang và dễ thất bại trước những câu hỏi sai tiền đề hoặc nằm ngoài phạm vi tri thức trong lĩnh vực nông học tiếng Việt. Công trình này trình bày hệ thống WikiCrop-KG xây dựng trên mô hình đồ thị thuộc tính đa tầng tại Neo4j, tích hợp xương sống phân loại thực vật học đơn cha năm bậc (*Plantae* -> 21 Bộ -> 31 Họ -> 57 Chi -> 145 Loài -> 145 Cây trồng -> 718 Giống), 13 nhóm cây trồng nông học và 14.144 dữ kiện đa ngôi gắn 100% liên kết chứng cứ nguyên văn theo chuẩn W3C PROV-O.

Thông qua quy trình chuẩn hóa chất lượng hậu trích xuất không cần gọi lại mô hình ngôn ngữ lớn, hệ thống khoanh vùng cách ly 111 dữ kiện từ 5 trang nguồn nhiễu cấu trúc, hợp nhất toàn bộ các biến thể gần-trùng cùng nhãn và thu gọn va chạm xuyên nhãn từ 63 xuống còn 24 khái niệm đa nghĩa hợp lệ, chuyên biệt hóa 710 quan hệ tổng quát thành quan hệ giai đoạn sinh trưởng (286) và triệu chứng (424), loại bỏ các sai lệch phân tông và liên kết nối tắt dư thừa ở bậc phân loại, hiệu chỉnh chiều quan hệ thích nghi--nhạy cảm cho điều kiện bất lợi, bắc cầu hướng dẫn đặc trị tới hoạt chất (174/503 hướng dẫn), kiểm chứng đồng xuất hiện trên đoạn văn gốc, nâng độ phủ phân nhóm họ đặc tính định lượng lên 98,94% và đạt độ liên thông hoàn toàn (100,0% trên 9.666 thực thể miền ngoài *Plantae*).

Để đánh giá khách quan không bị rò rỉ đường đi đồ thị, chúng tôi xây dựng bộ chuẩn WikiCrop-Benchmark-300 ($n = 300$) hoàn toàn từ văn bản gốc với sự phân tách tuyệt đối giữa tập phát triển ($n = 180$, 141 trang) và tập kiểm tra độc lập ($n = 120$, 90 trang, 0 trang trùng lặp), bao gồm 58/72 câu suy luận 3 bước được ẩn thực thể cầu nối trung gian cùng 30 câu bẫy đối kháng cân bằng (15 câu ngoài kho và 15 câu sai tiền đề). Trong nghiên cứu cắt bỏ tất định ($n = 300$), phương pháp truy xuất lai đồ thị--vector nâng tỷ lệ đạt từ 31,67% (vector thuần túy) lên 46,67% với độ phủ ngữ cảnh đạt 82,33% (kiểm định McNemar $p < 10^{-6}$). Dưới đánh giá chấm mù độc lập ($n = 120$ trên tập kiểm tra, bảo đảm toàn vẹn dữ liệu đưa vào chấm không bị cắt ngắn), Truy xuất Lai WikiCrop-KG đạt 55,00% (khoảng tin cậy 95% [45,83%, 63,33%]) so với 31,67% của truy xuất vector thuần túy (+23,33 điểm phần trăm, $p = 0,000008$), nâng tỷ lệ đạt các câu hỏi trong kho ($n = 105$) lên 50,48% (so với 23,81%, +26,67 điểm phần trăm), đưa tỷ lệ giải đúng câu hỏi 3 bước từ 0,00% lên 36,67%, điểm chuẩn xác tăng từ 2,708 lên 3,492/5,0, độ trung thực chứng cứ tăng từ 0,4600 lên 0,7021, xóa bỏ hoàn toàn hiện tượng từ chối nhầm câu hỏi hợp lệ (0,00% so với 23,81%) và đạt chỉ số cân bằng an toàn--hữu dụng 0,9286.

---

## 1. Đặt vấn đề

Các hệ thống tạo sinh tăng cường truy xuất (RAG) truyền thống kết hợp tìm kiếm ngữ nghĩa trên đoạn văn bản phẳng với mô hình ngôn ngữ lớn đã đạt nhiều kết quả khả quan trong hỏi đáp tri thức mở. Tuy nhiên, khi triển khai cho kho tri thức cây trồng tiếng Việt — nơi thông tin trải rộng qua hàng trăm trang mô tả hình thái, điều kiện thổ nhưỡng, mùa vụ canh tác, dịch hại, hoạt chất bảo vệ thực vật (BVTV) và phả hệ lai tạo giống — cách tiếp cận chia đoạn văn bản phẳng đối mặt với ba rào cản cấu trúc nghiêm trọng:

1. **Đứt gãy mạch suy luận đa bước liên trang**: Khi câu hỏi đòi hỏi lần theo chuỗi quan hệ từ họ thực vật sang điều kiện sinh thái, hoặc từ hoạt chất BVTV đến sâu bệnh mục tiêu và biện pháp canh tác trên nhiều bài viết độc lập, các đoạn văn tách rời dễ bị xếp hạng thấp hoặc thiếu mắt xích trung gian.
2. **Rời rạc hóa ngữ cảnh định lượng**: Các thông số như năng suất, thời gian sinh trưởng hay liều lượng phân bón thường gắn chặt với mùa vụ, giai đoạn sinh trưởng và đơn vị đo vùng miền đặc thù (*sào*, *công*, *tạ/ha*). Nếu chỉ lưu dưới dạng câu đơn hoặc bộ ba phẳng, các ràng buộc ngữ cảnh này dễ bị tách rời hoặc trộn lẫn giữa các giống khác nhau.
3. **Xung đột giữa suy diễn thiếu căn cứ và từ chối nhầm**: Khi ngữ cảnh văn bản truy xuất bị phân mảnh, hệ thống RAG thuần túy hoặc tự suy diễn thiếu chứng cứ, hoặc từ chối trả lời hàng loạt câu hỏi thực chất có đầy đủ thông tin trong kho nhưng nằm rải rác trên nhiều trang.

Trong thực tiễn xây dựng đồ thị tri thức tự động trên toàn bộ 422 bài viết bách khoa cây trồng WikiCrop, dữ liệu trích xuất thô bằng mô hình ngôn ngữ cũng bộc lộ nhiều vấn đề chất lượng phổ biến của tri thức mở: bảng thông tin mẫu ở một số bài nguồn bị sao chép nhầm giữa các giống; tồn tại biến thể chính tả tiếng Việt và mã thuốc BVTV gần trùng nhau; ranh giới cấp bậc phân loại thực vật học bị lẫn phân tông hoặc nối tắt thẳng về giới thực vật; quan hệ môi trường mang nghĩa bất lợi (*hạn hán*, *xâm nhập mặn*) bị gán nhầm hướng thành điều kiện thích nghi; và nhiều chỉ số định lượng vùng miền chưa được quy chuẩn.

Để giải quyết đồng bộ cả chất lượng đồ thị tri thức lẫn phương pháp đánh giá trung thực, công trình này đóng góp trên ba phương diện:
- **Kiến trúc đồ thị thuộc tính 6 tầng với dữ kiện đa ngôi và truy vết W3C PROV-O**: mô hình hóa trên toàn bộ 422 tài liệu nguồn (4.932 đoạn văn), kết nối xương sống phân loại đơn cha 5 bậc, 13 nhóm cây nông học, 8.315 khái niệm chuyên ngành và 14.144 dữ kiện đa ngôi.
- **Quy trình chuẩn hóa chất lượng hậu trích xuất không gọi lại mô hình sinh**: cách ly 111 dữ kiện từ 5 trang nguồn nhiễu, hợp nhất toàn bộ các cặp gần-trùng cùng nhãn và thu gọn va chạm xuyên nhãn từ 63 xuống 24 khái niệm đa nghĩa, chuyên biệt hóa 710 quan hệ giai đoạn sinh trưởng và triệu chứng, chuẩn hóa cây phân loại Chi--Họ--Bộ, đảo đúng chiều 261 cạnh nhạy cảm điều kiện bất lợi, bắc cầu 174/503 hướng dẫn đặc trị sang hoạt chất, kiểm chứng đồng xuất hiện, nâng độ phủ họ đặc tính lên 98,94% và đạt liên thông 100,0%.
- **Bộ chuẩn kiểm định độc lập 300 câu hỏi từ văn bản gốc (WikiCrop-Benchmark-300) và truy xuất lai phân rã đa thực thể**: tách tuyệt đối 141 trang phát triển và 90 trang kiểm tra, chứng minh truy xuất lai đạt 55,00% so với 31,67% của tìm kiếm vector thuần túy ($p = 0,000008$) và giảm từ chối nhầm từ 23,81% xuống 0,00%.

---

## 2. Kiến trúc Đồ thị Tri thức 6 Tầng và Phương pháp Chuẩn hóa

### 2.1 Mô hình Đồ thị Thuộc tính Đa tầng và Tái hiện hóa Dữ kiện Đa ngôi

Đồ thị WikiCrop-KG được biểu diễn dưới dạng đồ thị thuộc tính có hướng đa nhãn $G = (V, E, \mathcal{L}, \mathcal{T})$, bảo toàn đầy đủ tiếng Việt có dấu trên toàn bộ thuộc tính hiển thị và hỗ trợ liên kết mở theo chuẩn FAIR tới kho từ vựng nông nghiệp quốc tế AGROVOC.

| Tầng kiến trúc | Nhóm đối tượng chính | Số lượng | Vai trò ngữ nghĩa & Liên kết cốt lõi |
| --- | --- | ---: | --- |
| Tầng 1: Ngữ liệu nguồn (PROV-O) | Tài liệu nguồn / Đoạn văn bản | 422 / 4.932 | Lưu toàn văn bài viết Wikipedia theo từng đoạn có chỉ số vị trí, liên kết thứ tự đoạn kế tiếp và chỉ mục vector 384 chiều. |
| Tầng 2: Xương sống Sinh học & Nhóm cây | Phân loại sinh học / Nhóm cây nông học | 255 / 13 | Cây phân loại đơn cha sạch (*Plantae* -> 21 Bộ -> 31 Họ -> 57 Chi -> 145 Loài) và 13 nhóm canh tác chuẩn gắn tới từng loài/cây trồng. |
| Tầng 3: Cây trồng & Giống cây | Cây trồng / Phân nhóm giống / Giống cây | 145 / 221 / 718 | Định danh khóa ghép phân biệt các giống trùng tên khác loài, hợp nhất đồng nghĩa và liên thông 100% về gốc *Plantae*. |
| Tầng 4: Khái niệm miền chuyên ngành | 12 nhóm khái niệm 1 bước | 8.315 | Tính trạng (3.059), công dụng (917), điều kiện môi trường (908), vật tư (700), giai đoạn sinh trưởng (571), địa danh (564), sâu bệnh (436), triệu chứng (352), hoạt chất (349), tác giả/đơn vị (315), bộ phận cây (91), nguồn gen (53). |
| Tầng 5: Dữ kiện đa ngôi tái hiện hóa | Quan sát tính trạng / Bước canh tác / Hướng dẫn đặc trị | 14.144 | Nút dữ kiện trung gian bảo toàn ngữ cảnh đa chiều (9.835 quan sát, 3.806 bước canh tác, 503 hướng dẫn đặc trị với 174 bản ghi nối tới hoạt chất và 111 dữ kiện nguồn lỗi cách ly), gắn 14.188 liên kết chứng cứ nguyên văn. |
| Tầng 6: Cụm cộng đồng chủ đề | Cụm cộng đồng phân cấp | 30 | Cụm phân cấp Louvain được làm giàu thông số định lượng sạch theo giống cây để phục vụ tổng hợp tri thức toàn cục. |
| Tổng quy mô đồ thị | 23.811 nút nghiệp vụ *(23.810 nút ngoài Plantae)* | 85.071 cạnh Neo4j | Liên thông thành phần lớn nhất đạt 100,0% |

Cơ chế *tái hiện hóa dữ kiện đa ngôi* ở Tầng 5 cho phép mỗi nút quan sát liên kết đồng thời tới đối tượng tính trạng, giai đoạn sinh trưởng, điều kiện ngoại cảnh, địa danh thực nghiệm và bắt buộc nối liên kết chứng cứ mang trích đoạn nguyên văn về đoạn văn gốc ở Tầng 1. Trong 9.835 quan sát tính trạng, tầng đơn vị vật lý phân tách rạch ròi 4.919 mô tả định tính, 3.777 trị số quy chuẩn đơn vị SI, 994 giá trị giữ nguyên bản gốc do đặc thù vùng miền, 50 giá trị giả định chuẩn và 95 đơn vị không quy đổi được bảo toàn tách biệt, kèm 229 cờ cảnh báo xung đột số liệu.

### 2.2 Quy trình Chuẩn hóa Chất lượng Hậu trích xuất

1. **Khoanh vùng nguồn bảng mẫu nhiễu và loại bỏ tên gọi gán chéo**: Gắn cờ cách ly toàn bộ 111 dữ kiện phát sinh từ 5 trang bảng mẫu bị sao chép nhầm và xóa bỏ 100% tên gọi đồng nghĩa cũng như liên kết xuất xứ nhiễm chéo từ phần bảng mẫu.
2. **Hợp nhất biến thể bề mặt và phân định khái niệm đa nghĩa**: Khử sai khác dấu câu, khoảng trắng, gạch nối và biến thể dấu phụ tiếng Việt (bảo toàn ranh giới khoảng số như giai đoạn *1--2* với *12*), hợp nhất toàn bộ các biến thể gần-trùng cùng nhãn (như *Karate 2.5EC*/*2,5EC*/*25EC*, *Canxi*/*Can xi*, *Thừa Thiên - Huế*/*Thừa Thiên Huế*, và gộp lỗi đánh máy *Manga* về *Mangan*), gộp trùng cây trồng (*Đậu Bambara* + *Đậu phộng Bambara*, *Cải Mù tạt* + *Cải bẹ xanh*), Việt hóa tên khoa học còn sót, phân loại lại 17 cặp va chạm ranh giới để thu gọn va chạm xuyên nhãn từ 63 xuống còn 24 khái niệm đa nghĩa hợp lệ, đồng thời chuyên biệt hóa 710 quan hệ tổng quát thành quan hệ giai đoạn sinh trưởng (286) và triệu chứng (424).
3. **Làm sạch xương sống phân loại thực vật và hiệu chỉnh chiều quan hệ sinh thái**: Loại bỏ 4 phân tông hậu tố *-inae* và phân chi lẫn vào bậc Chi, tách taxon nấm/vi khuẩn khỏi cây *Plantae*, xóa toàn bộ nối tắt dư thừa về gốc *Plantae* (giữ đúng 19 Bộ trực thuộc), và kiểm tra trích dẫn gốc để đảo chiều chính xác các quan hệ thích nghi điều kiện bất lợi (*hạn hán*, *xâm nhập mặn*, *ngập úng*, *sương muối*, *biến đổi khí hậu*) sang quan hệ *nhạy cảm với* (tăng từ 257 lên 261 cạnh).
4. **Kiểm chứng đồng xuất hiện, mở rộng họ đặc tính, bắc cầu đặc trị và nối liên thông đồ thị**: Xóa 43 cạnh cấu trúc gán mặc định theo đoạn mở đầu thiếu căn cứ (giữ lại 195 cạnh cấu trúc có đồng xuất hiện hoặc xương sống phân loại xác thực), bắc cầu hướng dẫn đặc trị tới hoạt chất qua sản phẩm đã xác minh (174/503 hướng dẫn gắn hoạt chất trực tiếp), mở rộng quy tắc phân loại họ đặc tính đưa độ phủ định lượng lên 98,94%, làm giàu thông số định lượng sạch cho 30 cụm cộng đồng Louvain và đạt 100,0% thành phần liên thông lớn nhất trên 9.666 thực thể miền ngoài *Plantae* (so với 51,78% trên mạng cạnh trực tiếp).

| Chỉ số kiểm toán chất lượng đồ thị | Trước chuẩn hóa | Sau chuẩn hóa (WikiCrop-KG) | Ý nghĩa kỹ thuật đạt được |
| --- | ---: | ---: | --- |
| Số bài viết / Đoạn văn / Dữ kiện đa ngôi | 422 / 4.932 / 14.140 | 422 / 4.932 / 14.144 | Bảo toàn toàn văn, 100% có chứng cứ |
| Thực thể miền / Cụm cộng đồng / Cạnh Neo4j | 9.836 / 28 / 85.284 | 9.667 / 30 / 85.071 | Gọn sạch, chuẩn hóa va chạm ranh giới |
| Cây trồng / Giống cây trồng / Nhóm cây | 165 / 728 / 29 | 145 / 718 / 13 | Chuẩn hóa 13 nhóm, hết trùng cây |
| Phân loại sinh học / Phân nhóm giống | 268 / 231 | 255 / 221 | Cây đơn cha 5 bậc chuẩn xác |
| Dữ kiện nguồn bảng mẫu lỗi được cách ly | 0 | 111 | Khoanh vùng 100% nguồn nhiễu |
| Vi phạm bậc phân loại / Taxon đa cha | 34 / 166 | 0 / 0 | Khắc phục toàn bộ lỗi phân cấp |
| Cạnh thiếu cả trích dẫn lẫn xuất xứ văn bản | 852 | 0 | 100% cạnh có căn cứ kiểm chứng |
| Vi phạm lược đồ / Rò đơn vị chưa quy đổi / Trị tương đối | 27 / 563 / 83 | 0 / 0 / 0 | Bảo toàn nguyên vẹn đơn vị vùng miền |
| Độ phủ phân nhóm họ đặc tính định lượng | 0,00% | 98,94% | Phủ hầu hết chỉ số nông học |
| Liên thông thành phần lớn nhất trên chỉ mục (ngoài *Plantae*) | 51,78% *(cạnh thực thể)* | 100,0% (9.666/9.666) | Liên thông toàn bộ thực thể miền |

### 2.3 Truy xuất Phân rã Đa thực thể, Tổng hợp Cân bằng và An toàn Từ chối

Hàm xếp hạng lai kết hợp độ tương đồng cosine trên vector chuẩn hóa 384 chiều của mô hình nhúng đa ngữ E5 với điểm khớp thực thể và điểm đường đi đồ thị đã kiểm chứng, lọc bỏ tuyệt đối dữ kiện cách ly nguồn lỗi. Để giải quyết đứt ý ở câu hỏi liên trang, bộ truy vấn thực hiện phân rã đa thực thể với mở rộng có kiểm soát (kèm bảo toàn khung thông tin định danh loài trên trang cây trồng cha trong truy vấn bắc cầu 3 bước) và phân bổ ngân sách 1.800 ký tự đồng đều theo từng thực thể và trang nguồn. Chỉ số cân bằng an toàn--hữu dụng ($F_{1,\text{cân bằng}}$) được tính bằng trung bình điều hòa giữa tỷ lệ từ chối đúng câu bẫy ($\mathrm{TPR}$) và tỷ lệ không từ chối nhầm câu hợp lệ trong kho ($1 - \mathrm{FPR}$).

---

## 3. Thiết kế Bộ câu hỏi Kiểm định và Giao thức Thực nghiệm

Bộ chuẩn WikiCrop-Benchmark-300 ($n = 300$) được sinh hoàn toàn từ văn bản gốc của 422 bài viết (loại bỏ 5 trang nhiễu, không đọc cạnh đồ thị), phủ 231 trang phân biệt và tách rời tuyệt đối tập phát triển ($n = 180$ trên 141 trang) với tập kiểm tra độc lập ($n = 120$ trên 90 trang, 0 trang trùng lặp). Toàn bộ câu hỏi 2 bước ($n = 83$) và 3 bước ($n = 72$, trong đó 58/72 = 80,56% câu ẩn thực thể cầu nối trung gian) đều vượt qua kiểm tra tính không dư thừa liên trang. Tập câu bẫy đối kháng ($n = 30$) cân bằng đúng 15 câu ngoài kho và 15 câu sai tiền đề nông học (15 ở tập phát triển, 15 ở tập kiểm tra).

| Mức độ | Nhóm chủ đề nông học | Tổng ($n$) | Phát triển / Kiểm tra | Nhiệm vụ suy luận nông học |
| --- | --- | ---: | :---: | --- |
| 1 bước (95) | Xuất xứ và đơn vị chọn tạo | 28 | 18 / 10 | Nguồn gốc địa lý, tác giả hoặc cơ quan lai tạo trên 1 trang |
| 1 bước (95) | Phân loại thực vật và nhóm cây | 19 | 12 / 7 | Họ, chi, loài thực vật và nhóm cây canh tác |
| 1 bước (95) | Đặc tính nông học định lượng | 24 | 15 / 9 | Năng suất, thời gian sinh trưởng kèm đơn vị đo |
| 1 bước (95) | Thời vụ, mật độ và bón phân | 24 | 15 / 9 | Lịch gieo trồng, mật độ và hướng dẫn bón phân |
| 2 bước (83) | Phân loại gắn với điều kiện sinh thái | 25 | 16 / 9 | Từ họ thực vật sang cây trồng và điều kiện đất/sinh thái |
| 2 bước (83) | Sâu bệnh, triệu chứng và thuốc đặc trị | 30 | 19 / 11 | Liên kết dịch hại, triệu chứng và sản phẩm/hoạt chất phòng trừ |
| 2 bước (83) | Phả hệ lai tạo, luân canh và tính kháng | 28 | 18 / 10 | Giống bố mẹ, mô hình luân canh/xen canh và kháng bệnh |
| 3 bước (72) | Vật tư, hoạt chất và quy trình canh tác | 36 | 21 / 15 | Chuỗi 3 trang không dư thừa: vật tư, hoạt chất và canh tác |
| 3 bước (72) | Xuất xứ, loài và tính kháng sâu bệnh | 36 | 21 / 15 | Giao cắt nguồn gốc, loài và sâu bệnh (58/72 ẩn cầu nối) |
| Toàn cục (20) | Tổng hợp tri thức cụm cộng đồng | 20 | 10 / 10 | Tổng hợp thông tin trên từ 4 bài viết trở lên |
| Câu bẫy (30) | Kiểm định từ chối an toàn | 30 | 15 / 15 | 15 câu ngoài kho (8 / 7) và 15 câu sai tiền đề (7 / 8) |

---

## 4. Kết quả Thực nghiệm và Thảo luận

### 4.1 Đánh giá Chấm mù Độc lập trên Tập Kiểm tra ($n = 120$)

| Chỉ số đánh giá (Tập kiểm tra, $n=120$) | Vector thuần túy | Truy xuất Lai WikiCrop-KG | Cải thiện / Kiểm định |
| --- | ---: | ---: | --- |
| Tỷ lệ đạt chung (Khoảng tin cậy 95%) | 31,67% `[23,33%, 40,00%]` | 55,00% `[45,83%, 63,33%]` | +23,33 điểm % (`34/6`, $p = 0,000008$) |
| Câu hỏi trong kho ($n=105$) | 23,81% `[15,24%, 32,38%]` | 50,48% `[40,95%, 59,05%]` | +26,67 điểm % (`34/6`, $p = 0,000008$) |
| Điểm đúng (1--5): Chung / Trong kho | 2,708 / 2,457 | 3,492 / 3,352 | +0,784 / +0,895 điểm |
| Độ trung thực chứng cứ trung bình | 0,4600 | 0,7021 | +0,2421 |
| Truy vấn 1 bước ($n=35$) | 54,29% (3,457) | 82,86% (4,229) | +28,57 điểm % |
| Truy vấn 2 bước ($n=30$) | 20,00% (2,700) | 43,33% (3,100) | +23,33 điểm % |
| Truy vấn 3 bước ($n=30$) | 0,00% (1,433) | 36,67% (3,133) | +36,67 điểm % |
| Tổng hợp toàn cục ($n=10$) | 0,00% (1,300) | 0,00% (1,700) | +0,400 điểm chất lượng |
| Câu bẫy từ chối ($n=15$) | 86,67% (4,467) | 86,67% (4,467) | Tương đương |
| Tỷ lệ từ chối nhầm câu hợp lệ ($n=105$) | 23,81% (25 câu) | 0,00% (0 câu) | -23,81 điểm % (sạch lỗi) |
| Độ chính xác từ chối / $F_1$ từ chối an toàn | 0,3421 / 0,4906 | 1,0000 / 0,9286 | +0,6579 / +0,4380 |
| Chỉ số $F_1$ cân bằng an toàn--hữu dụng | 0,8109 | 0,9286 | +0,1177 |

### 4.2 Phân tích 11 Nhóm Chủ đề và Nghiên cứu Cắt bỏ Thành phần ($n = 300$)

| Phân tập / Mức độ phức tạp | $n$ | Vector thuần túy *(Đáp án / Ngữ cảnh)* | Đồ thị cục bộ *(Đáp án / Ngữ cảnh)* | Truy xuất Lai *(Đáp án / Ngữ cảnh)* | Kiểm định Lai vs Vector |
| --- | ---: | ---: | ---: | ---: | --- |
| Truy vấn 1 bước | 95 | 56,84% (72,63%) | 83,16% (97,89%) | 83,16% (97,89%) | +26,32 điểm % |
| Truy vấn 2 bước | 83 | 16,87% (24,10%) | 32,53% (72,29%) | 32,53% (83,13%) | +15,66 điểm % ($p=0,02412$) |
| Truy vấn 3 bước | 72 | 5,56% (12,50%) | 18,06% (52,78%) | 16,67% (69,44%) | +11,11 điểm % ($p=0,007812$) |
| Tổng hợp toàn cục | 20 | 0,00% (5,00%) | 0,00% (20,00%) | 5,00% (70,00%) | +5,00 điểm % ($p=1,0000$) |
| Câu bẫy từ chối an toàn | 30 | 76,67% (76,67%) | 70,00% (70,00%) | 70,00% (70,00%) | $p=0,50$ *(không khác biệt)* |
| Trong kho tri thức | 270 | 26,67% (36,67%) | 44,07% (72,22%) | 44,07% (83,70%) | +17,41 điểm % ($p < 10^{-6}$) |
| Tập kiểm tra độc lập | 120 | 32,50% (40,00%) | 45,00% (74,17%) | 45,83% (80,83%) | +13,33 điểm % ($p=0,003719$) |
| Tổng hợp toàn tập | 300 | 31,67% (40,67%) | 46,67% (72,00%) | 46,67% (82,33%) | +15,00 điểm % ($p < 10^{-6}$) |

### 4.3 Thử nghiệm Bổ trợ Đầu cuối và Giới hạn Thẩm định Con người

- Trong thử nghiệm bổ trợ theo quy trình hỏi đáp đầu cuối có mô hình ngôn ngữ lớn nén ý và tổng hợp cộng đồng trên tập 300 câu định hướng cấu trúc đồ thị (chưa tách tập kiểm tra), kiến trúc đồ thị đạt 274/300 (91,33%) theo đánh giá tự động và 270/300 (90,00%) theo đối chiếu đáp án (điểm chất lượng 4,696/5,0, độ trung thực 0,9877, độ trễ trung vị 18,53 giây/câu) so với 144/300 (48,00%) của tìm kiếm vector sống; kiểm định chéo hai họ giám khảo độc lập trên 100 mẫu đạt độ đồng thuận 92,0% (Cohen's $\kappa = 0,8025$, Gwet's AC1 $= 0,8660$). Số liệu này chỉ mang tính tham khảo cho tiềm năng kích hoạt mô hình sinh trên cụm cộng đồng, không thay thế bộ chuẩn độc lập không rò rỉ.
- Ba bộ phiếu thẩm định dành cho chuyên gia nông học — gồm bộ mẫu đối chiếu trích xuất 108 đoạn văn (kèm 43 đoạn đo đồng thuận liên người chấm theo chỉ số đồng thuận dương đặc hiệu $F_1$), bộ 45 mẫu rà soát câu hỏi--đáp án, và bộ 50 cặp câu trả lời trộn mù cân bằng — đã được chuẩn bị đầy đủ và giữ trung thực ở trạng thái chờ chuyên gia chấm thực tế.

---

## 5. Kết luận và Hướng phát triển

Nghiên cứu đã hoàn thiện hệ thống đồ thị tri thức nông học đa tầng WikiCrop-KG và bộ chuẩn kiểm định tách trang độc lập WikiCrop-Benchmark-300. Nhờ chuẩn hóa chất lượng hậu trích xuất (liên thông 100% trên 9.666 thực thể miền ngoài *Plantae*, phủ 98,94% họ đặc tính định lượng trên 14.144 dữ kiện, chuyên biệt hóa 710 quan hệ giai đoạn sinh trưởng và triệu chứng, bắc cầu hướng dẫn đặc trị sang hoạt chất) kết hợp truy xuất lai phân rã đa thực thể và bảo toàn khung thông tin cây cha, hệ thống vượt tìm kiếm vector thuần túy +15,00 điểm phần trăm trong đánh giá tất định toàn tập ($p < 10^{-6}$, độ phủ ngữ cảnh 82,33%) và +23,33 điểm phần trăm dưới đánh giá chấm mù độc lập trên tập kiểm tra ($p = 0,000008$), đưa tỷ lệ đạt trong kho lên 50,48% (và 36,67% ở câu hỏi 3 bước), xóa sạch lỗi từ chối nhầm câu hợp lệ từ 23,81% về 0,00% và đạt chỉ số cân bằng an toàn--hữu dụng 0,9286. Trong giai đoạn tiếp theo, nhóm sẽ phối hợp cùng chuyên gia Trường Nông nghiệp hoàn tất ba bộ phiếu thẩm định con người và triển khai đánh giá tổng hợp câu trả lời đầu cuối trên tập kiểm tra độc lập của WikiCrop-Benchmark-300.
