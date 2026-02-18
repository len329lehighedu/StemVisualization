import numpy as np
import pysindy as ps
from bokeh.plotting import figure, curdoc
from bokeh.models import ColumnDataSource, Slider, Div
from bokeh.layouts import column, row
from sklearn.preprocessing import StandardScaler

# 1. TẠO DỮ LIỆU VỚI MẬT ĐỘ CAO (Tăng mẫu để chống nhiễu)
def generate_gas_data(n, noise_level):
    n_samples = 2000 # Tăng lên 2000 mẫu để bù đắp nhiễu
    R = 8.314
    V = np.random.uniform(1.2, 5.0, n_samples)
    T = np.random.uniform(273.0, 373.0, n_samples)
    
    nR_true = n * R
    P_clean = (nR_true * T) / V
    # Nhiễu trắng Gaussian
    P_noisy = P_clean + np.random.normal(0, noise_level * 5, n_samples)
    
    return V, T, P_noisy, nR_true

# 2. KHỞI TẠO
V_init, T_init, P_init, nR_init = generate_gas_data(0.01, 0.05)
source = ColumnDataSource(data={'V': V_init, 'P': P_init, 'T': T_init})

# 3. WIDGETS
n_s = Slider(start=0.005, end=0.05, value=0.01, step=0.005, title="Số mol (n)")
noise_s = Slider(start=0, end=0.5, value=0.05, step=0.01, title="Nhiễu (Noise σ)")
thresh_s = Slider(start=0.001, end=0.5, value=0.05, step=0.01, title="SINDy Threshold")

p = figure(title="Thí nghiệm Khí lý tưởng (Robust Discovery)", width=600, height=400)
p.scatter('V', 'P', source=source, color="navy", alpha=0.2, legend_label="Dữ liệu nhiễu")

result_div = Div(text="", width=800)

def update(attr, old, new):
    n_val = n_s.value
    noise_val = noise_s.value
    thr = thresh_s.value
    
    V, T, P, nR_true = generate_gas_data(n_val, noise_val)
    source.data = {'V': V, 'P': P, 'T': T}
    
    # CHUẨN HÓA DỮ LIỆU (Bí kíp để không ra số tỷ tỷ)
    X = np.stack([P, V, T], axis=1)
    
    # Định nghĩa Library: x0=P, x1=V, x2=T
    # Ta tìm x0 = f(x1, x2)
    lib = ps.CustomLibrary(library_functions=[lambda x: x, lambda x, y: x / y])
    
    # DÙNG SR3 - THUẬT TOÁN CHỐNG NHIỄU MẠNH NHẤT
    optimizer = ps.SR3(max_iter=1000)
    
    model = ps.SINDy(feature_library=lib, optimizer=optimizer)
    model.fit(X, t=1.0)
    
    # Trích xuất hệ số nR (vị trí cuối cùng trong mảng hệ số của P)
    try:
        coeffs = model.coefficients()
        nR_discovered = coeffs[0, -1]
        variation = abs(nR_discovered - nR_true) / nR_true * 100
    except:
        nR_discovered = 0
        variation = 100

    # Cập nhật bảng kết quả
    result_div.text = f"""
    <div style="padding: 20px; border-radius: 10px; background-color: #f8f9fa; border: 2px solid #2c3e50;">
        <h2 style="margin-top: 0; color: #2c3e50;">KẾT QUẢ PHÂN TÍCH ROBUST</h2>
        <table style="width: 100%; font-size: 16px;">
            <tr><td><b>Hệ số nR lý thuyết:</b></td> <td style="color: blue;">{nR_true:.5f}</td></tr>
            <tr><td><b>SINDy tìm được:</b></td> <td style="color: red;">{nR_discovered:.5f}</td></tr>
            <tr><td><b>Sai lệch (Variation):</b></td> <td style="font-size: 20px;"><b>{variation:.2f} %</b></td></tr>
        </table>
        <p><i>* Gợi ý: Nếu sai số cao, hãy tăng nhẹ Threshold để SINDy lọc nhiễu tốt hơn.</i></p>
    </div>
    """

for s in [n_s, noise_s, thresh_s]:
    s.on_change('value_throttled', update)

update(None, None, None)
layout = column(row(column(n_s, noise_s, thresh_s), p), result_div)
curdoc().add_root(layout)