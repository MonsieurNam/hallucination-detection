# **Giải pháp cho Cuộc thi UIT Data Science Challenge 2025 - Bảng B: LLM Hallucination Detection**

Dự án này trình bày một pipeline hoàn chỉnh để giải quyết bài toán phát
hiện và phân loại ảo giác thông tin (hallucination) trong các mô hình
ngôn ngữ lớn (LLM) cho tiếng Việt. Giải pháp đã đạt được kết quả ấn
tượng, chứng tỏ hiệu quả của phương pháp fine-tuning LLM hiện đại.

-   **Cuộc thi:** [UIT Data Science Challenge
    2025](https://www.facebook.com/uit.datascience)
-   **Bảng thi:** Bảng B - LLM Hallucination Detection

## **Thành tích Nổi bật**

  ------------------------------------------------------------------------------
  Tập Dữ liệu                 F1-Macro Score        Ghi chú
  --------------------- --------------------------- ----------------------------
  **Public Test Set             **\~0.80**          Đạt được trên tập
  (Chính thức từ BTC)**                             `vihallu-public-test.csv`.

  **Custom Validation           **0.8503**          Điểm số cao nhất đạt được
  Set (20% từ tập                                   trong quá trình tối ưu hóa.
  train)**                                          
  ------------------------------------------------------------------------------

`<br>`{=html}

## **Tổng quan về Bài toán**

Mục tiêu là xây dựng một mô hình có khả năng phân loại phản hồi
(response) của một LLM vào một trong ba lớp sau, dựa trên một ngữ cảnh
(context) cho trước:

-   **`NO`**: Phản hồi hoàn toàn trung thực và nhất quán với ngữ cảnh.
-   **`INTRINSIC`**: Phản hồi chứa thông tin mâu thuẫn hoặc bóp méo
    thông tin có trong ngữ cảnh.
-   **`EXTRINSIC`**: Phản hồi bổ sung thêm thông tin mới không có trong
    ngữ cảnh.

Đây là một bài toán kiểm tra tính trung thực (faithfulness) trong một
bối cảnh khép kín, không yêu cầu kiến thức bên ngoài.

## **Phương pháp Tiếp cận**

Giải pháp của chúng tôi dựa trên chiến lược **Instruction Fine-tuning**
sử dụng **QLoRA** trên các mô hình LLM 7 tỷ tham số. Phương pháp này
"dạy" cho LLM thực hiện nhiệm vụ phân loại như một bài toán sinh văn bản
có điều kiện, giúp tận dụng tối đa khả năng lập luận và hiểu ngữ cảnh
sâu của chúng.

### **Kiến trúc & Kỹ thuật Chính**

1.  **Mô hình Nền (Backbone Model):**
    -   **`Viet-Mistral/Vistral-7B-Chat`**: Mô hình LLM tiếng Việt hàng
        đầu, được chọn làm "nhà vô địch" nhờ hiệu suất vượt trội trên
        các tác vụ tiếng Việt.
    -   **`Qwen/Qwen2.5-7B-Instruct`**: Một mô hình SOTA khác cũng được
        thử nghiệm, cho thấy tiềm năng mạnh mẽ.
2.  **Kỹ thuật Fine-tuning (QLoRA):**
    -   **Quantization:** Tải mô hình với trọng số được lượng tử hóa
        4-bit (`nf4`, `double_quant`) để giảm đáng kể yêu cầu VRAM, cho
        phép huấn luyện trên một GPU duy nhất.
    -   **LoRA (Low-Rank Adaptation):** Chỉ huấn luyện một số lượng nhỏ
        các "adapter" được thêm vào các lớp attention và MLP, trong khi
        giữ nguyên 99.9% trọng số gốc của LLM. Điều này giúp quá trình
        fine-tuning cực kỳ hiệu quả về mặt tài nguyên.
3.  **Tối ưu hóa Huấn luyện (Completion-Only Loss):**
    -   Chúng tôi sử dụng `DataCollatorForCompletionOnlyLM` từ thư viện
        `trl`. Kỹ thuật này chỉ tính toán loss trên phần nhãn (`NO`,
        `INTRINSIC`, `EXTRINSIC`) và bỏ qua (mask) phần còn lại của
        prompt.
    -   **Lợi ích:** Giúp mô hình tập trung 100% năng lực vào việc học
        cách phân loại chính xác, thay vì lãng phí tài nguyên để học lại
        cách viết prompt, dẫn đến hội tụ nhanh hơn và F1-score cao hơn.

## **Cấu trúc Dự án**

    uit-dsc-2025/
    ├── data/
    │   ├── vihallu-train.csv         # Dữ liệu huấn luyện
    │   └── vihallu-public-test.csv   # Dữ liệu test từ BTC
    ├── train_qlora_vihallu.py        # Script huấn luyện chính (phiên bản nâng cao)
    ├── predict_and_evaluate.py       # Script dự đoán và đánh giá trên tập test
    ├── submission.csv                # File kết quả dự đoán
    └── README.md                     # File này

## **Hướng dẫn Tái tạo Kết quả**

### **1. Yêu cầu**

-   Python 3.9+
-   CUDA 11.8+
-   PyTorch 2.1+
-   Các thư viện Python khác: `transformers`, `peft`, `trl`,
    `bitsandbytes`, `accelerate`, `datasets`, `pandas`, `scikit-learn`.

Cài đặt các thư viện cần thiết:

``` bash
pip install -U torch transformers peft trl bitsandbytes accelerate datasets pandas scikit-learn
```

### **2. Huấn luyện (Fine-tuning)**

Sử dụng script `train_qlora_vihallu.py` để fine-tune mô hình. Lệnh dưới
đây là cấu hình đã cho kết quả tốt nhất (F1 \~0.85 trên tập validation).

``` bash
python3 train_qlora_vihallu.py   --model_name "Viet-Mistral/Vistral-7B-Chat"   --data_path "./data/vihallu-train.csv"   --output_dir "./results_vistral_2_epochs"   --epochs 2   --batch_size 4   --grad_accum 1   --lr 1e-4   --warmup_ratio 0.03   --max_seq_len 2048   --lora_r 32   --lora_alpha 16   --lora_dropout 0.05   --use_bf16  # Bật nếu GPU hỗ trợ (A100, L4, H100)
```

Sau khi hoàn tất, các trọng số adapter LoRA sẽ được lưu tại
`./results_vistral_2_epochs/final_checkpoint`.

### **3. Dự đoán & Đánh giá (Inference)**

Sử dụng script `predict_and_evaluate.py` để chạy dự đoán trên tập test
và tự động tính toán F1-score.

``` bash
python3 predict_and_evaluate.py   --base_model_name "Viet-Mistral/Vistral-7B-Chat"   --adapter_path "./results_vistral_2_epochs/final_checkpoint"   --test_data_path "./data/vihallu-public-test.csv"   --output_path "./submission.csv"   --batch_size 8
```

Script sẽ in ra báo cáo phân loại chi tiết và F1-Macro score trên
terminal, đồng thời tạo ra file `submission.csv` với các dự đoán.

## **Kết luận & Hướng phát triển**

Giải pháp đã chứng minh sức mạnh vượt trội của việc fine-tuning các LLM
hiện đại với các kỹ thuật tối ưu như QLoRA và Completion-Only Loss cho
các tác vụ NLP chuyên biệt.

**Hướng phát triển tiềm năng:** - **Ensemble:** Kết hợp dự đoán từ nhiều
mô hình khác nhau (ví dụ: Vistral, Qwen, và các mô hình encoder như
PhoBERT) để tăng độ ổn định và chính xác. - **Tối ưu Hyperparameter:**
Sử dụng các công cụ như Optuna hoặc Ray Tune để tìm kiếm không gian siêu
tham số một cách tự động. - **Augmentation:** Thử nghiệm các kỹ thuật
tăng cường dữ liệu như back-translation hoặc paraphrasing để cải thiện
khả năng tổng quát hóa của mô hình.
