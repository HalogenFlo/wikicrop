# Product Requirements Document (PRD)
# Hệ thống Tra cứu Tri thức Nông nghiệp Thông minh bằng Đồ thị Tri thức và Chatbot Video

## 1. Tổng quan dự án

### 1.1 Tên dự án
Hệ thống tra cứu tri thức nông nghiệp thông minh bằng đồ thị tri thức và chatbot video

### 1.2 Mô tả ngắn
Hệ thống cho phép người dùng đặt câu hỏi bằng ngôn ngữ tự nhiên tiếng Việt về các vấn đề kỹ thuật nông nghiệp. Dữ liệu đầu vào được trích xuất từ video YouTube, chuẩn hoá theo ontology quốc tế, lưu trữ trong đồ thị tri thức Neo4j và trả lời dựa trên bằng chứng video gốc có timestamp. Mục tiêu là giảm thời gian tra cứu, tăng độ tin cậy của câu trả lời và cung cấp nguồn dữ liệu có thể kiểm chứng.

### 1.3 Bối cảnh
Các kiến thức kỹ thuật nông nghiệp chủ yếu được chia sẻ dưới dạng video, lời nói và transcript không có cấu trúc. Người dùng thường gặp khó khăn khi phải tra cứu nhanh các thông tin như triệu chứng bệnh, thuốc trị bệnh, kỹ thuật canh tác và biện pháp phòng trừ. Hệ thống cần chuyển dữ liệu phi cấu trúc thành tri thức có tổ chức, có liên kết, có nguồn rõ ràng và dễ truy vấn.

---

## 2. Mục tiêu dự án

### 2.1 Mục tiêu kinh doanh
- Tăng tốc độ tra cứu thông tin kỹ thuật nông nghiệp
- Cung cấp câu trả lời có căn cứ rõ ràng
- Hỗ trợ khuyến nông và tư vấn kỹ thuật hiệu quả hơn
- Xây dựng kho tri thức có thể mở rộng theo thời gian

### 2.2 Mục tiêu người dùng
- Tìm câu trả lời nhanh bằng ngôn ngữ tự nhiên
- Xem đoạn video gốc chứa thông tin cần thiết
- Xác minh bằng chứng từ video tại timestamp tương ứng
- Không mất thời gian xem toàn bộ video dài

### 2.3 Mục tiêu hệ thống
- Thu thập dữ liệu video và transcript
- Chuẩn hoá dữ liệu bằng ontology quốc tế
- Trích xuất thực thể và quan hệ nông nghiệp
- Lưu trữ dưới dạng đồ thị tri thức
- Hỗ trợ truy vấn bằng template Cypher và GraphRAG
- Trả lời có nguồn gốc và có minh chứng

---

## 3. Người dùng mục tiêu

### 3.1 Người dùng chính
- Bà con nông dân
- Cán bộ khuyến nông
- Chuyên gia nông nghiệp
- Nhân viên kỹ thuật và tư vấn trong lĩnh vực nông nghiệp

### 3.2 Yêu cầu từ người dùng
- Giao diện đơn giản, dễ dùng
- Câu trả lời ngắn gọn nhưng có căn cứ
- Có thể kiểm tra bằng chứng từ video gốc
- Hệ thống phải hỗ trợ tiếng Việt tự nhiên

---

## 4. Vấn đề hiện tại

- Dữ liệu kỹ thuật nông nghiệp chủ yếu nằm trong video và transcript dài
- Người dùng mất thời gian lớn khi tra cứu thủ công
- Thông tin có thể bị mơ hồ, trùng lặp hoặc không được chuẩn hoá
- Hệ thống tìm kiếm văn bản truyền thống thiếu tính suy luận và thiếu bằng chứng
- Khả năng xác minh nguồn thông tin từ video hiện chưa có

---

## 5. Giải pháp đề xuất

Hệ thống tích hợp các công đoạn sau:
- Tự động phát hiện video khuyến nông mới trên YouTube theo danh sách kênh, từ khoá và chủ đề nông nghiệp
- Thu thập transcript phụ đề từ video YouTube mới và cũ
- Chia dữ liệu thành đoạn theo thời gian
- Trích xuất thực thể và quan hệ bằng mô hình PhoBERT-NER
- Chuẩn hoá tri thức theo ontology quốc tế
- Lưu trữ trong Neo4j dưới dạng Knowledge Graph
- Cập nhật đồ thị tri thức theo kiểu incremental ingestion khi có dữ liệu mới
- Trả lời câu hỏi bằng template Cypher hoặc GraphCypherQAChain
- Cung cấp video dẫn chứng kèm timestamp cho từng câu trả lời

### 5.1 Yêu cầu mới: phát hiện video khuyến nông mới
Hệ thống phải có khả năng phát hiện và thu thập video mới từ YouTube theo các tiêu chí sau:
- danh sách kênh khuyến nông, video chuyên đề, hoặc playlist mục tiêu
- từ khoá liên quan đến nông nghiệp, cây trồng, sâu bệnh, phân bón, kỹ thuật canh tác
- kiểm tra video mới trong khoảng thời gian định kỳ (ví dụ: mỗi ngày / mỗi tuần)
- chỉ chọn video có ngôn ngữ tiếng Việt để phục vụ người dùng nông dân Việt Nam
- lọc video phù hợp với phạm vi miền của hệ thống trước khi ingest
- lưu lại thông tin video mới và trigger pipeline xử lý tri thức để cập nhật đồ thị

### 5.2 Cập nhật đồ thị tri thức liên tục
Khi có video mới được phát hiện, hệ thống phải:
- thêm video mới vào kho nguồn dữ liệu
- ingest transcript và metadata
- trích xuất entities mới và relationship mới
- merge node/edge với dữ liệu cũ theo normalized_name + ontology_uri
- bảo toàn bằng chứng cũ và mới
- cập nhật graph mà không phá vỡ các node và câu trả lời hiện có

---

## 6. Ontology chuẩn quốc tế

### 6.1 Mục đích của ontology
Ontology đóng vai trò chuẩn hoá tri thức để gắn kết dữ liệu từ nhiều video thành một mô hình thống nhất, có thể truy vấn và suy luận. Trong dự án này, ontology không chỉ dùng để gán nhãn cho dữ liệu mà còn giúp:
- chuẩn hoá tên gọi các thực thể
- tránh trùng lặp và đồng nghĩa không kiểm soát
- kết nối cây trồng, sâu bệnh, triệu chứng, thuốc và kỹ thuật
- tạo nền tảng cho tra cứu và suy luận đồ thị

### 6.2 Ontology nền được sử dụng
Dự án sẽ sử dụng các ontology và vocabularies chuẩn quốc tế làm tham chiếu chính:
- AGROVOC: bộ từ vựng kiểm soát và ontology nông nghiệp nền tảng
- Crop Ontology: chuẩn hoá khái niệm và thuộc tính cây trồng
- Plant Ontology: mô tả cấu trúc thực vật và bộ phận cây
- Plant Disease / plant health vocabularies: chuẩn hoá bệnh hại, triệu chứng và các khái niệm liên quan
- FoodOn (nếu cần mở rộng đến chuỗi sản phẩm nông nghiệp)

Ngoài ra, dự án cần mở rộng thêm lớp tri thức chuyên biệt cho miền canh tác thực tế theo transcript, bao gồm:
- SoilCondition: đất chua, đất mặn, đất nghèo dinh dưỡng, đất nén, đất thiếu hữu cơ
- Nutrient: đạm, lân, kali, hữu cơ, vi lượng
- Fertilizer: phân vô cơ, phân hữu cơ, phân hỗn hợp, phân chậm tan, phân nano
- Toxicity: độc chất do phèn, độc mặn, độc axit, độc hóa học
- PlantStress: suy yếu bộ rễ, thiếu dinh dưỡng, stress môi trường
- ManagementPractice: rửa phèn, rửa mặn, bón vôi, bón cân đối, nghỉ vụ, cải tạo đất
- GrowthStage: giai đoạn đẻ nhánh, ra bông, chín hạt
- Recommendation: khuyến nghị xử lý theo tình huống cụ thể

### 6.3 Mục tiêu triển khai ontology
- Dùng ontology quốc tế làm lớp chuẩn hoá tri thức
- Map các thuật ngữ tiếng Việt trong transcript/video sang các khái niệm chuẩn quốc tế
- Mở rộng lớp miền chuyên biệt cho đất, độc chất, dinh dưỡng và kỹ thuật canh tác
- Giữ cho dữ liệu trong đồ thị tương thích với tiêu chuẩn nông nghiệp quốc tế
- Tăng khả năng mở rộng và tương tác với các hệ thống tri thức khác trong tương lai

### 6.4 Nhóm khái niệm chính trong mô hình dự án
- Crop: cây trồng
- SoilCondition: điều kiện đất, pH, độ mặn, độ chua, độ nghèo dinh dưỡng
- Toxicity: độc chất do phèn, mặn, axit, hóa học
- PlantStress: stress do thiếu dưỡng, rễ yếu, bất lợi môi trường
- Nutrient: đạm, lân, kali, hữu cơ, vi lượng
- Fertilizer: phân bón hóa học, hữu cơ, hỗn hợp, chậm tan
- ManagementPractice: biện pháp rửa phèn, bón vôi, cải tạo đất, bón phân cân đối
- GrowthStage: giai đoạn phát triển của cây
- Pest_Disease: sâu bệnh, loài gây hại
- Symptom: triệu chứng bệnh
- Technique: kỹ thuật canh tác, phòng trừ, chăm sóc
- PlantPart: bộ phận cây (rễ, lá, thân, quả, hoa)
- Recommendation: khuyến nghị xử lý, bón phân, cải tạo đất
- Evidence: bằng chứng từ transcript/video

### 6.5 Quan hệ chính
- grown_in
- causes
- affects
- has_symptom
- reduces
- leads_to
- provides
- applied_at
- improves
- targets
- supports
- requires
- has_growth_stage
- affected_by
- indicates
- recommended_in
- part_of
- has_plant_part
- associated_with

### 6.6 Quy trình map dữ liệu tiếng Việt sang ontology quốc tế
1. Trích xuất thực thể tiếng Việt từ transcript
2. Chuẩn hoá dạng chữ và cú pháp
3. Tìm khớp với ontology quốc tế (AGROVOC / Crop Ontology / Plant Ontology / disease vocab)
4. Mở rộng với lớp miền mới: SoilCondition, Nutrient, Fertilizer, ManagementPractice, Toxicity, GrowthStage
5. Nếu không có khớp trực tiếp, tạo bản ghi nội bộ tạm thời và gắn với nhãn chuẩn tương ứng
6. Lưu bản đồ ánh xạ tiếng Việt → ontology chuẩn trong hệ thống
7. Đồng bộ lại vào đồ thị Neo4j

### 6.7 Ví dụ ánh xạ
- “Lúa” → Crop concept trong ontology chuẩn
- “Đất phèn” → SoilCondition concept
- “Độ chua” / “pH thấp” → SoilCondition / PlantStress concept
- “Ngộ độc phèn” → Toxicity concept
- “Vàng lá” → Symptom concept
- “Rầy nâu” → Pest_Disease concept
- “Ridomil Gold” → Pesticide_Fertilizer concept
- “Bón vôi” → ManagementPractice concept
- “Tỉa cành” → Technique concept
- “Giai đoạn đẻ nhánh” → GrowthStage concept

### 6.8 Lợi ích của ontology chuẩn quốc tế và miền mở rộng
- Tăng độ tin cậy của tri thức
- Hạn chế trùng lặp và mơ hồ
- Mô hình phản ánh đúng thực tế canh tác và triệu chứng trong transcript
- Hỗ trợ suy luận nguyên nhân – triệu chứng – xử lý
- Dễ mở rộng sang cơ sở dữ liệu nông nghiệp khác
- Dễ công bố nghiên cứu và tích hợp với các hệ thống khoa học quốc tế

---

## 6. Seed Data Strategy

### 6.1 Mục tiêu của giai đoạn khởi tạo
Giai đoạn đầu của dự án không nên bắt đầu từ một kho dữ liệu lớn và ngẫu nhiên. Thay vào đó, hệ thống cần xây dựng một “seed dataset” đủ mạnh để tạo nền tri thức ban đầu, hỗ trợ kiểm thử và cho phép các query cơ bản hoạt động đúng ngay từ ngày đầu triển khai.

### 6.2 Cách thức lựa chọn dữ liệu ban đầu
Admin sẽ chủ động tìm và chọn các video YouTube phù hợp theo tiêu chí sau:
- video bằng tiếng Việt
- nội dung liên quan trực tiếp đến nông nghiệp, khuyến nông, cây trồng, sâu bệnh, phân bón, kỹ thuật canh tác, đất, dinh dưỡng, bảo vệ thực vật
- có nội dung rõ ràng và có thể trích xuất transcript hoặc phụ đề
- có độ tin cậy cao và nguồn chuyên môn rõ ràng
- không chứa nội dung rác, quảng cáo lạc chủ đề hoặc video thiếu kiến thức kỹ thuật

### 6.3 Quy trình khởi tạo dữ liệu
1. Tìm các kênh, playlist hoặc video có nội dung khuyến nông, kỹ thuật nông nghiệp và bằng tiếng Việt.
2. Đưa các video đề xuất vào danh sách chờ review (candidate queue).
3. Admin xem xét tiêu đề, mô tả, kênh phát hành, nội dung và mức độ phù hợp.
4. Admin thực hiện hành động: Approve, Reject, hoặc Pending.
5. Chỉ video được Approve mới được đưa vào pipeline ingest.
6. Sau khi ingest, dữ liệu được đưa vào Neo4j như seed graph ban đầu.

### 6.4 Mục tiêu của seed dataset
- tạo nền tri thức ban đầu cho đồ thị
- kiểm chứng ontology và graph schema với dữ liệu thực tế
- phục vụ thử nghiệm query cơ bản như đất chua, bệnh cây, phân bón, triệu chứng, kỹ thuật xử lý
- giảm rủi ro khi hệ thống bắt đầu áp dụng discovery tự động cho video mới

### 6.5 Cơ chế review và phê duyệt
Video mới phát hiện được từ kênh hoặc từ khoá sẽ không tự động được chèn vào đồ thị. Thay vào đó, hệ thống phải hiển thị trong một danh sách review cho admin với các thông tin sau:
- video_id
- title
- channel_name
- language
- description
- publish_date
- agriculture_relevance_score
- status: pending_review / approved / rejected
- review_note

### 6.6 Lý do cần seed data trước khi mở auto-discovery
Việc xây dựng kho dữ liệu ban đầu là cần thiết vì:
- giúp hệ thống có dữ liệu thực tế ngay từ đầu
- cho phép kiểm nghiệm ontology với các ví dụ thật
- tăng độ tin cậy của graph và các câu hỏi đầu tiên của người dùng
- giảm nguy cơ ingest dữ liệu sai miền hoặc nội dung không phù hợp

### 6.7 Sau giai đoạn seed data
Sau khi kho tri thức ban đầu đủ lớn và ổn định, hệ thống sẽ chuyển sang mô hình hoạt động tự động hơn:
- phát hiện video mới
- đưa vào review queue
- admin approve hoặc reject
- approved videos mới đi qua pipeline ingest và cập nhật đồ thị

---

## 7. Yêu cầu chức năng

### FR-01: Thu thập dữ liệu video
Hệ thống phải:
- lấy transcript hoặc phụ đề từ playlist YouTube
- chia nội dung thành đoạn theo thời gian
- lưu trữ mốc thời gian và URL dẫn chứng
- phát hiện video mới trên YouTube từ nguồn có chọn lọc (kênh, playlist, từ khoá, chủ đề)
- chỉ xử lý video bằng tiếng Việt để phục vụ nông dân Việt Nam
- thu thập video mới định kỳ để bổ sung dữ liệu vào kho kiến thức

### FR-02: Trích xuất thực thể
Hệ thống phải nhận diện các thực thể sau:
- Crop
- SoilCondition
- Toxicity
- PlantStress
- Nutrient
- Fertilizer
- ManagementPractice
- GrowthStage
- Pest_Disease
- Pesticide_Fertilizer
- Symptom
- Technique
- PlantPart
- Recommendation

### FR-03: Chuẩn hoá theo ontology
Hệ thống phải:
- map mỗi thực thể sang khái niệm ontology chuẩn quốc tế
- mở rộng với lớp miền chuyên biệt cho đất, độc chất, dinh dưỡng và kỹ thuật canh tác
- chuẩn hoá tên gọi đồng nghĩa
- lưu trữ thông tin mapping

### FR-04: Tạo đồ thị tri thức
Hệ thống phải:
- lưu vào Neo4j các nút và quan hệ
- gộp các nút trùng lặp bằng APOC
- bảo toàn mảng timestamp_url cho từng bằng chứng

### FR-05: Cập nhật đồ thị tri thức theo dữ liệu mới
Hệ thống phải:
- chạy pipeline ingest cho video mới phát hiện được
- cập nhật lại đồ thị tri thức mà không cần rebuild toàn bộ hệ thống
- gộp node cũ và mới bằng `normalized_name + label + ontology_uri`
- bảo toàn evidence và timestamp của từng video mới
- cho phép định kỳ cập nhật (scheduled refresh) hoặc trigger khi có video mới

### FR-06: Tra cứu nhanh
Hệ thống phải hỗ trợ:
- Template Cypher cho câu hỏi phổ biến
- GraphCypherQAChain cho câu hỏi phức tạp

### FR-06: Trả lời có căn cứ
Mỗi câu trả lời phải:
- dựa trên nút và quan hệ trong đồ thị
- có mốc thời gian video
- có liên kết đến video gốc

### FR-07: Giao diện chatbot
Hệ thống phải:
- nhận câu hỏi tiếng Việt
- trả lời có cấu trúc rõ ràng
- nhúng video YouTube tại timestamp thích hợp
- cho phép người dùng kiểm chứng thông tin

### FR-08: Dashboard đánh giá
Hệ thống phải hiển thị:
- Faithfulness
- Answer Relevance
- Context Precision
- Context Recall

---

## 8. Yêu cầu phi chức năng

### NFR-01: Tốc độ
- Template Cypher: dưới 0,5 giây
- GraphRAG: dưới 3 giây

### NFR-02: Chi phí
- Ưu tiên triển khai local/on-premise
- Giảm phụ thuộc vào API trả phí
- Tận dụng mô hình xử lý nội bộ

### NFR-03: Độ tin cậy
- Không tạo thông tin không có bằng chứng
- Không trả lời mơ hồ khi không đủ dữ liệu
- Câu trả lời phải có nguồn gốc minh bạch

### NFR-04: Tính mở rộng
- Có thể bổ sung dữ liệu mới mà không cần xây dựng lại từ đầu
- Có thể mở rộng ontology và thêm thực thể mới

### NFR-05: Bảo trì và tương thích
- Dễ thay đổi ontology
- Dễ tích hợp dữ liệu mới từ nguồn khác
- Dễ mở rộng với các thành phần AI mới

---

## 9. Luồng người dùng chính

### 9.1 Luồng tra cứu bệnh cây trồng
1. Người dùng nhập câu hỏi: “Cây bưởi bị vàng lá thì bệnh gì?”
2. Hệ thống phân tích câu hỏi
3. Hệ thống nhận diện thực thể và tìm mối quan hệ trong đồ thị
4. Hệ thống trả lời bệnh và triệu chứng
5. Hệ thống hiển thị video dẫn chứng trong đúng mốc thời gian

### 9.2 Luồng tra cứu phương pháp khuyến nghị
1. Người dùng hỏi về cách xử lý hoặc phương pháp canh tác
2. Hệ thống tìm kỹ thuật liên quan trong đồ thị
3. Hệ thống trả lời phương án phù hợp
4. Hệ thống hiển thị nguồn video và timestamp

---

## 10. Tiêu chí thành công

Hệ thống được coi là thành công khi:
- Dữ liệu video được xử lý và lưu trong đồ thị tri thức
- Câu hỏi về nông nghiệp tiếng Việt được trả lời dựa trên tri thức đã chuẩn hoá
- Mỗi câu trả lời có nguồn video và timestamp
- Hệ thống sử dụng ontology chuẩn quốc tế làm nền
- Hệ thống có thể mở rộng để thêm video và dữ liệu mới
- Dashboard đánh giá Ragas hoạt động ổn định

---

## 11. Deliverables

1. Ứng dụng chatbot Streamlit
2. Hệ thống thu thập và chuẩn hoá transcript YouTube
3. Mô hình PhoBERT-NER
4. Neo4j Knowledge Graph
5. Dashboard đánh giá Ragas
6. Tài liệu vận hành và triển khai
7. Bản đồ ánh xạ ontology tiếng Việt → ontology chuẩn quốc tế

---

## 12. Out of Scope

- Tư vấn trực tiếp thay thế chuyên gia
- Các chức năng thương mại hoặc quảng cáo
- Cung cấp kết luận y tế pháp lý
- Hệ thống không thuộc phạm vi kiểm định nông nghiệp cấp quốc gia

---

## 13. Kết luận

Dự án này nhấn mạnh việc xây dựng hệ thống tri thức nông nghiệp theo hướng chuẩn quốc tế, với ontology như lớp chuẩn hoá trung tâm. Việc sử dụng AGROVOC và các ontology nông nghiệp chuẩn quốc tế giúp đảm bảo tính khoa học, mở rộng, tương thích và độ tin cậy cho hệ thống tra cứu, từ đó nâng cao hiệu quả cho người dùng cuối và khả năng triển khai trong nghiên cứu và ứng dụng thực tế.

---

## 14. Bản quyền và ghi chú

- Tài liệu này là phiên bản PRD cho dự án nghiên cứu và triển khai hệ thống.
- Ontology quốc tế được sử dụng như một chuẩn tham chiếu để chuẩn hoá tri thức nông nghiệp.
- Các khái niệm cụ thể có thể được điều chỉnh phù hợp với dữ liệu thực tế và nguồn dữ liệu sẵn có trong từng giai đoạn phát triển.
