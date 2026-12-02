# Notebook vẽ hình cho paper 3600 mẫu

Mở notebook bằng Google Colab và chọn **Run All**. Các notebook Hình 1–5 tự chứa mã vẽ, không cần GPU, không train và không cần thư mục `src`.

| Hình trong paper | Notebook | Tệp xuất dùng trong `paper-eng.tex` |
|---|---|---|
| Hình 1: ba giai đoạn hệ thống | [colab_draw_fig01_system.ipynb](colab_draw_fig01_system.ipynb) | `system_data_3600.pdf`, `system_training_3600.pdf`, `system_inference_3600.pdf` |
| Hình 2: kiến trúc | [colab_draw_fig02_architecture.ipynb](colab_draw_fig02_architecture.ipynb) | `architecture_3600.pdf` |
| Hình 3: HNF, FiLM, attention | [colab_draw_fig03_blocks.ipynb](colab_draw_fig03_blocks.ipynb) | `blocks_3600.pdf` |
| Hình 4: hai nhánh loss | [colab_draw_fig04_objective.ipynb](colab_draw_fig04_objective.ipynb) | `loss_3600.pdf` |
| Hình 5: ECG thật và sai số | [colab_draw_fig05_results.ipynb](colab_draw_fig05_results.ipynb) | `waveforms_3600.pdf`, `waveforms_zoom_3600.pdf`, `waveforms_error_3600.pdf` |

## Chỉnh và xuất

1. Chỉnh màu/cỡ chữ ở cell cấu hình, nhãn/toạ độ trong cell vẽ.
2. Chạy lại cell vẽ để xem kết quả ngay trong notebook.
3. Bật `EXPORT_FILES=True` tại cell cuối để xuất PDF vector, PNG 600 dpi và SVG.
4. Chỉ bật `DOWNLOAD_ZIP=True` khi muốn tải. Mặc định không tự ghi hoặc tải tệp.
5. Chép PDF vào `output/pdf/figures/` của dự án hoặc thư mục hình tương ứng trên Overleaf. Tên tệp khớp paper hiện tại.

## Dữ liệu của Hình 5

Notebook nhúng đúng ba vector thật dài 3600 mẫu đang dùng trong paper: tham chiếu, nhiễu và dự đoán U4. Mẫu mặc định là **1672, record sel16795, q=1.26**, được chọn gần trung vị PRD trên 5012 đoạn. Vì thế có thể tái tạo hình mà không tải toàn bộ dữ liệu hoặc chạy inference.

Để vẽ mẫu khác, đặt cả `DATA_PATH` tới bundle QTDB và `PREDICTION_PATH` tới kết quả U4 đã lưu, sau đó chọn `SAMPLE_ID`. Hai tệp phải thuộc cùng tập test, có cùng ID và biên độ gốc. Notebook tính lại metric cho đoạn được chọn; PRD dùng tham chiếu đã trừ trung bình. Cực trị dùng để phóng to không phải annotation R-peak lâm sàng.

## Hai notebook phụ

- [colab_draw_fig06_loss.ipynb](colab_draw_fig06_loss.ipynb): lịch sử loss, mặc định đọc **U3–3600**, best epoch 99. Muốn vẽ U4 phải cung cấp log U4 đúng run và đổi `MODEL_LABEL`. Không phải Hình 6 của paper hiện tại.
- [colab_draw_fig07_baseline_ecg.ipynb](colab_draw_fig07_baseline_ecg.ipynb): so sánh thêm các đầu ra U4/TFCDiff/DeScoD trên cùng đoạn 3600 mẫu. Cần bundle và thư mục dự đoán. Không phải Hình 7 của paper hiện tại.

Giả mã **Algorithm 1** được viết trực tiếp bằng LaTeX trong paper; không cần notebook vẽ thành ảnh.

Các bản notebook cũ được giữ tại `tmp/figure_notebooks_before_3600/`. Mã dựng các notebook chính là `tools/update_figure_notebooks_3600.py`.
